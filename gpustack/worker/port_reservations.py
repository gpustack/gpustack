from contextlib import contextmanager
import os
import threading
from typing import Dict, Iterable, Iterator, Optional, Set, Tuple, Union
from uuid import UUID, uuid4

from gpustack_runtime import envs as runtime_envs
import gpustack_runtime.deployer as runtime_deployer
from gpustack_runtime.deployer import (
    DockerDeployer,
    KubernetesDeployer,
    PodmanDeployer,
)

from gpustack.client import ClientSet
from gpustack.schemas.models import ModelInstance, member_worker_ids
from gpustack.schemas.port_reservations import PortClaimResult
from gpustack.utils import network
from gpustack.utils.model_instance_workers import (
    WORKLOAD_RESTART_COUNT_LABEL,
    get_model_instance_workloads,
)
from gpustack.utils.runtime import is_benchmark_workload, is_cache_service_workload

_TERMINAL_POD_PHASES = frozenset({"Succeeded", "Failed"})
_kubernetes_deployer_active = False
_kubernetes_deployer_lock = threading.Lock()
_kubernetes_deployer_instance: Optional[KubernetesDeployer] = None


def _has_kubernetes_config() -> bool:
    """Return True when in-cluster env or kubeconfig indicates Kubernetes."""
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        return True
    get_client = getattr(KubernetesDeployer, "_get_client", None)
    return callable(get_client) and get_client() is not None


def _is_kubernetes_deployer() -> bool:
    """Return True when this worker runs under the Kubernetes deployer.

    Decoupled from live API reachability so a transient Kubernetes API outage
    fails closed instead of silently skipping Pod hostPort checks.
    """
    global _kubernetes_deployer_active
    deploy = runtime_envs.GPUSTACK_RUNTIME_DEPLOY.lower()
    if deploy == "kubernetes":
        return True
    if deploy != "auto":
        return False
    if _kubernetes_deployer_active:
        return True
    if DockerDeployer.is_supported():
        return False
    if KubernetesDeployer.is_supported():
        _kubernetes_deployer_active = True
        return True
    if not PodmanDeployer.is_supported() and _has_kubernetes_config():
        _kubernetes_deployer_active = True
        return True
    return False


def _get_kubernetes_deployer() -> KubernetesDeployer:
    """Return a cached KubernetesDeployer instance for workload listing."""
    global _kubernetes_deployer_instance
    deployer_map = getattr(runtime_deployer, "_DEPLOYERS_MAP", None)
    if isinstance(deployer_map, dict):
        deployer = deployer_map.get("kubernetes")
        if deployer is not None:
            return deployer
    if _kubernetes_deployer_instance is None:
        with _kubernetes_deployer_lock:
            if _kubernetes_deployer_instance is None:
                _kubernetes_deployer_instance = KubernetesDeployer()
    return _kubernetes_deployer_instance


def _list_kubernetes_workloads():
    """List workloads directly from the Kubernetes deployer without fallback."""
    return _get_kubernetes_deployer().list()


def model_instance_workload_names(instance: ModelInstance, worker_id: int) -> Set[str]:
    """Collect the runtime workload names owned by one model instance on a worker."""
    names: Set[str] = set()
    workloads = get_model_instance_workloads(instance, worker_id)
    if workloads is not None:
        names.update(item.name for item in workloads if item.name)
    metadata = instance.get_deployment_metadata(worker_id)
    if metadata and metadata.name:
        names.add(metadata.name)
    return names


def _pod_host_ports(pod) -> Set[int]:
    """Extract host ports held by a non-terminal Kubernetes Pod.

    Kubelet's NodePorts predicate counts every non-terminal Pod bound to the
    node — including Pending pods mid-image-pull and Terminating pods whose
    deletion has not completed yet — and Kubernetes defaults hostPort to
    containerPort whenever hostNetwork is enabled.
    """
    phase = getattr(getattr(pod, "status", None), "phase", None)
    if phase in _TERMINAL_POD_PHASES:
        return set()
    spec = getattr(pod, "spec", None)
    if spec is None:
        pod_name = getattr(getattr(pod, "metadata", None), "name", None) or "<unknown>"
        raise RuntimeError(f"Non-terminal Kubernetes Pod {pod_name} is missing spec")
    host_network = bool(getattr(spec, "host_network", False))
    ports: Set[int] = set()
    containers = list(getattr(spec, "containers", None) or []) + list(
        getattr(spec, "init_containers", None) or []
    )
    for container in containers:
        for port_spec in getattr(container, "ports", None) or []:
            host_port = getattr(port_spec, "host_port", None)
            if host_port:
                ports.add(int(host_port))
            elif host_network:
                container_port = getattr(port_spec, "container_port", None)
                if container_port:
                    ports.add(int(container_port))
    return ports


def _is_own_runtime_workload(
    status,
    *,
    model_instance_id: Optional[int],
    cache_instance_id: Optional[int],
    own_model_workloads: Set[str],
    own_cache_workloads: Set[str],
    own_model_restart_count: Optional[int] = None,
) -> bool:
    """Check whether a runtime workload belongs to the requesting owner."""
    labels = getattr(status, "labels", None) or {}
    name = getattr(status, "name", None)
    if is_benchmark_workload(status):
        return False
    if is_cache_service_workload(status):
        if cache_instance_id is None:
            return False
        owner_id = labels.get("cache-service-instance-id")
        if owner_id is not None:
            return owner_id == str(cache_instance_id)
        return name is not None and name in own_cache_workloads
    if model_instance_id is None:
        return False
    restart_label = labels.get(WORKLOAD_RESTART_COUNT_LABEL)
    if (
        restart_label is not None
        and own_model_restart_count is not None
        and restart_label != str(own_model_restart_count)
    ):
        return False
    owner_id = labels.get("gpustack.ai/model-instance-id")
    if owner_id is not None:
        return owner_id == str(model_instance_id)
    return name is not None and name in own_model_workloads


def _collect_kubernetes_runtime_ports(
    *,
    model_instance_id: Optional[int] = None,
    cache_instance_id: Optional[int] = None,
    own_model_workloads: Optional[Set[str]] = None,
    own_cache_workloads: Optional[Set[str]] = None,
    own_model_restart_count: Optional[int] = None,
) -> Tuple[Dict[Tuple[str, str], Set[int]], bool]:
    """Read host ports claimed by non-terminal Kubernetes Pods on this node.

    Returns a mapping of ``(pod_name, source)`` to claimed host ports together
    with whether any claiming Pod is actively terminating. Fails closed if the
    Kubernetes API cannot be read or returns incomplete Pod metadata.
    """
    if not _is_kubernetes_deployer():
        return {}, False

    statuses = _list_kubernetes_workloads()
    if statuses is None:
        raise RuntimeError("Kubernetes workload listing is unknown")

    own_models = own_model_workloads or set()
    own_caches = own_cache_workloads or set()
    claimed: Dict[Tuple[str, str], Set[int]] = {}
    pending_cleanup = False

    for status in statuses:
        pod = getattr(status, "_k_pod", None)
        if pod is None:
            raise RuntimeError(
                f"Kubernetes workload {getattr(status, 'name', '<unknown>')} "
                "is missing Pod metadata"
            )
        if _is_own_runtime_workload(
            status,
            model_instance_id=model_instance_id,
            cache_instance_id=cache_instance_id,
            own_model_workloads=own_models,
            own_cache_workloads=own_caches,
            own_model_restart_count=own_model_restart_count,
        ):
            continue
        ports = _pod_host_ports(pod)
        if not ports:
            continue
        metadata = getattr(pod, "metadata", None)
        terminating = getattr(metadata, "deletion_timestamp", None) is not None
        owner_name = getattr(metadata, "name", None) or getattr(
            status, "name", "unknown"
        )
        source = "terminating" if terminating else "runtime"
        claimed.setdefault((owner_name, source), set()).update(ports)
        if terminating:
            pending_cleanup = True

    return claimed, pending_cleanup


def model_instance_ports(instance: ModelInstance, worker_id: int) -> Set[int]:
    """Collect the serving ports and complete bands held on one worker."""
    workloads = get_model_instance_workloads(instance, worker_id)
    if workloads is not None:
        ports = {
            placement.api_port
            for item in workloads
            for placement in item.dp_rank_placements
            if placement.api_port is not None
        }
        for item in workloads:
            if item.component is not None:
                ports.update(
                    port
                    for port in (item.component.api_port, item.component.metrics_port)
                    if port is not None
                )
        # A published API band is an explicit pending allocation, including
        # before manifest registration. It is never an inference fallback.
        if workloads or any(
            name in (instance.named_ports or {})
            for name in ("_vllm_external_api", "_sglang_engine_api")
        ):
            for band in (instance.named_ports or {}).values():
                ports.update(range(band.base, band.base + max(band.count, 1)))
        return ports
    ports = set(instance.ports or [])
    if instance.port:
        ports.add(instance.port)
    for band in (instance.named_ports or {}).values():
        ports.update(range(band.base, band.base + max(band.count, 1)))
    if instance.distributed_servers:
        for subordinate in instance.distributed_servers.subordinate_workers or []:
            if subordinate.worker_id == worker_id:
                ports.update(subordinate.ports or [])
    return ports


class PortReservationSnapshot(set):
    """Unavailable ports and their owners from one allocation snapshot."""

    def __init__(self):
        super().__init__()
        self._owners: Dict[Tuple[str, Union[int, str], str], Set[int]] = {}
        self.assigned_model_ids: Set[int] = set()
        self.assigned_cache_ids: Set[int] = set()
        self.pending_cleanup = False

    def reserve(
        self,
        resource: str,
        instance_id: Union[int, str],
        ports: Iterable[int],
        source: str,
    ) -> None:
        """Record a reservation together with its resource and storage source."""
        ports = set(ports)
        self.update(ports)
        self._owners.setdefault((resource, instance_id, source), set()).update(ports)

    def describe(self, ports: Set[int]) -> str:
        """Describe only owners intersecting the requested ports."""
        descriptions = []
        for (resource, owner_id, source), reserved in sorted(
            self._owners.items(),
            key=lambda item: (
                item[0][0],
                isinstance(item[0][1], str),
                item[0][1],
                item[0][2],
            ),
        ):
            overlap = ports & reserved
            if overlap:
                owner = (
                    f"{resource} {owner_id}"
                    if resource == "pod"
                    else f"{resource} instance {owner_id}"
                )
                descriptions.append(f"{owner} ({source}) ports {sorted(overlap)}")
        return "; ".join(descriptions)


class WorkerPortReservations:
    """Share pending port allocations between model and cache workloads.

    Each manager uses its own instance ID namespace within this registry.
    Callers select ports and update their map inside ``allocation``; releases
    use the corresponding release method. These maps cover the interval
    before an allocation reaches the API and before a deleted workload stops.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.model_ports: Dict[int, Set[int]] = {}
        self.cache_ports: Dict[int, Tuple[int, ...]] = {}
        self.model_claims: Dict[int, Tuple[str, Set[int]]] = {}
        self._claim_generations: Dict[int, UUID] = {}
        self._claim_versions: Dict[int, UUID] = {}
        self._generation = 0

    def local_ports(self, model_instance_id: Optional[int] = None) -> Set[int]:
        """Read pending and active local reservations without a server callback."""
        with self.lock:
            ports = set()
            for instance_id, owned in self.model_ports.items():
                if instance_id != model_instance_id:
                    ports.update(owned)
            for instance_id, (_, owned) in self.model_claims.items():
                if instance_id != model_instance_id:
                    ports.update(owned)
            for owned in self.cache_ports.values():
                ports.update(owned)
            return ports

    @contextmanager
    def allocation(
        self,
        clientset: ClientSet,
        worker_id: int,
        *,
        model_instance_id: Optional[int] = None,
        cache_instance_id: Optional[int] = None,
    ) -> Iterator[PortReservationSnapshot]:
        """Yield unavailable ports while holding the lock for selection and registration.

        API reads run outside the lock so a slow server cannot block cleanup.
        A local allocation can be persisted and then released during those
        reads, so combining an old snapshot with current local maps is not
        sufficient. Retry if any allocation or release changed the generation.
        """
        while True:
            with self.lock:
                generation = self._generation
            taken = self._persisted_ports(
                clientset,
                worker_id,
                model_instance_id=model_instance_id,
                cache_instance_id=cache_instance_id,
            )
            with self.lock:
                if generation != self._generation:
                    continue
                for instance_id, ports in self.model_ports.items():
                    if instance_id != model_instance_id:
                        taken.reserve("model", instance_id, ports, "local")
                        if ports and instance_id not in taken.assigned_model_ids:
                            taken.pending_cleanup = True
                for instance_id, ports in self.cache_ports.items():
                    if instance_id != cache_instance_id:
                        taken.reserve("cache", instance_id, ports, "local")
                        if ports and instance_id not in taken.assigned_cache_ids:
                            taken.pending_cleanup = True
                for instance_id, (_, ports) in self.model_claims.items():
                    if instance_id != model_instance_id:
                        taken.reserve("model", instance_id, ports, "tentative")
                        if ports and instance_id not in taken.assigned_model_ids:
                            taken.pending_cleanup = True
                try:
                    yield taken
                finally:
                    self._generation += 1
                return

    def reserve_model(
        self,
        clientset: ClientSet,
        worker_id: int,
        instance_id: int,
        token: str,
        ports: Set[int],
        port_range: str,
        host: str,
        generation: UUID,
        replace_version: Optional[UUID] = None,
        recoverable: bool = True,
    ) -> PortClaimResult:
        """Fence a complete distributed allocation under the local allocation lock."""
        with self.allocation(
            clientset, worker_id, model_instance_id=instance_id
        ) as taken:
            previous = self.model_claims.get(instance_id)
            same_claim = previous == (token, ports)
            if not same_claim and generation != self._claim_generations.setdefault(
                instance_id, uuid4()
            ):
                # A stale attempt must refresh its snapshot; its ports may
                # still be free and must not be excluded from the next layout.
                return PortClaimResult(accepted=False)
            replacing = previous is not None and not same_claim
            if replacing:
                if (
                    not recoverable
                    or replace_version is None
                    or replace_version != self._claim_versions.get(instance_id)
                    or self.model_ports.get(instance_id)
                ):
                    return PortClaimResult(accepted=False)
            start, end = network.parse_port_range(port_range)
            owned = self.model_ports.get(instance_id, set())
            conflicts = {
                port
                for port in ports
                if port in taken
                or not start <= port <= end
                or (port not in owned and not network.is_port_available(port, host))
            }
            if conflicts:
                return PortClaimResult(
                    accepted=False, unavailable_ports=sorted(conflicts)
                )
            self.model_claims[instance_id] = (token, set(ports))
            if not same_claim:
                self._claim_versions[instance_id] = uuid4()
            if replacing:
                # Retire every in-flight request from the replaced allocation,
                # including requests that arrive after its replacement stops.
                self._claim_generations[instance_id] = uuid4()
            return PortClaimResult(accepted=True)

    def claim_state(self, instance_id: int) -> Tuple[UUID, Optional[UUID]]:
        """Read the request fence and tentative revision from one locked snapshot."""
        with self.lock:
            return (
                self._claim_generations.setdefault(instance_id, uuid4()),
                self._claim_versions.get(instance_id),
            )

    def claim_generation(self, instance_id: int) -> UUID:
        """Return the current request generation without retaining token history."""
        with self.lock:
            return self._claim_generations.setdefault(instance_id, uuid4())

    def release_claim(self, instance_id: int, token: str) -> None:
        """Cancel one attempt without releasing a committed workload's ports."""
        with self.lock:
            current = self.model_claims.get(instance_id)
            if not current or current[0] == token:
                self.model_claims.pop(instance_id, None)
                self._claim_versions.pop(instance_id, None)
                self._claim_generations[instance_id] = uuid4()
            self._generation += 1

    def hold_model(self, instance_id: int, ports: Set[int]) -> None:
        """Retain registered or adopted workload ports until confirmed cleanup."""
        with self.lock:
            held = self.model_ports.setdefault(instance_id, set())
            if not ports.issubset(held):
                held.update(ports)
                self._generation += 1

    def release_model(self, instance_id: int, forget_generation: bool = False) -> None:
        """Release a model's local reservation after its workload stops."""
        with self.lock:
            self.model_ports.pop(instance_id, None)
            self.model_claims.pop(instance_id, None)
            self._claim_versions.pop(instance_id, None)
            self._claim_generations[instance_id] = uuid4()
            if forget_generation:
                self._claim_generations.pop(instance_id, None)
            self._generation += 1

    def release_cache(self, instance_id: int) -> None:
        """Release a cache instance's local reservation after cleanup."""
        with self.lock:
            if self.cache_ports.pop(instance_id, None) is not None:
                self._generation += 1

    def runtime_ports(
        self,
        *,
        model_instance_id: Optional[int] = None,
        cache_instance_id: Optional[int] = None,
        own_model_workloads: Optional[Set[str]] = None,
        own_cache_workloads: Optional[Set[str]] = None,
        own_model_restart_count: Optional[int] = None,
    ) -> Tuple[Set[int], bool]:
        """Read host ports claimed by runtime Pods without holding the lock."""
        claimed, pending_cleanup = _collect_kubernetes_runtime_ports(
            model_instance_id=model_instance_id,
            cache_instance_id=cache_instance_id,
            own_model_workloads=own_model_workloads,
            own_cache_workloads=own_cache_workloads,
            own_model_restart_count=own_model_restart_count,
        )
        ports: Set[int] = set()
        for owned in claimed.values():
            ports.update(owned)
        return ports, pending_cleanup

    @staticmethod
    def _persisted_ports(
        clientset: ClientSet,
        worker_id: int,
        *,
        model_instance_id: Optional[int] = None,
        cache_instance_id: Optional[int] = None,
    ) -> PortReservationSnapshot:
        """Read other owners' persisted and runtime reservations outside the lock.

        Unpaginated API reads include instances whose watch events have not
        arrived after startup or reconnect. A failed read must abort allocation:
        an unknown reservation is not a free port. Rows retain their ports while
        starting, backing off or in ERROR, so no state filter applies here.
        On Kubernetes, non-terminal Pods on this node — including Terminating
        pods waiting for an in-flight image pull — still hold their hostPorts
        against kubelet admission even when no server row or listening socket
        remains.
        """
        # A model's worker_id only identifies its primary; subordinate placement
        # must be checked locally against the complete list.
        models = clientset.model_instances.list(
            params={"page": -1}, use_cache=False
        ).items
        caches = clientset.cache_service_instances.list(
            params={"worker_id": worker_id, "page": -1}, use_cache=False
        ).items

        taken = PortReservationSnapshot()
        own_model_workloads: Set[str] = set()
        own_cache_workloads: Set[str] = set()
        own_model_restart_count: Optional[int] = None
        for instance in models or []:
            if worker_id not in member_worker_ids(instance):
                continue
            taken.assigned_model_ids.add(instance.id)
            if instance.id == model_instance_id:
                own_model_workloads.update(
                    model_instance_workload_names(instance, worker_id)
                )
                own_model_restart_count = instance.restart_count or 0
            else:
                taken.reserve(
                    "model",
                    instance.id,
                    model_instance_ports(instance, worker_id),
                    "persisted",
                )
        for instance in caches or []:
            if instance.worker_id != worker_id:
                continue
            taken.assigned_cache_ids.add(instance.id)
            if instance.id == cache_instance_id:
                metadata = instance.get_deployment_metadata()
                if metadata and metadata.name:
                    own_cache_workloads.add(metadata.name)
            else:
                ports = set((instance.ports or {}).values())
                if instance.port:
                    ports.add(instance.port)
                taken.reserve("cache", instance.id, ports, "persisted")

        runtime_claimed, runtime_pending_cleanup = _collect_kubernetes_runtime_ports(
            model_instance_id=model_instance_id,
            cache_instance_id=cache_instance_id,
            own_model_workloads=own_model_workloads,
            own_cache_workloads=own_cache_workloads,
            own_model_restart_count=own_model_restart_count,
        )
        for (owner_name, source), ports in runtime_claimed.items():
            taken.reserve("pod", owner_name, ports, source)
        if runtime_pending_cleanup:
            taken.pending_cleanup = True
        return taken
