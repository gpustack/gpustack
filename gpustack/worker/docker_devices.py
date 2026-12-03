"""Apply the model's NVIDIA device assignment after Docker option mirroring."""

from copy import copy, deepcopy
import logging
import os
from pathlib import PurePosixPath

import docker
from gpustack_runtime import envs
from gpustack_runtime.deployer import (
    ContainerEnv,
    ContainerExecution,
    ContainerProfileEnum,
    DockerDeployer,
    OperationError,
    WorkloadPlan,
    create_workload as runtime_create_workload,
)
from gpustack_runtime.deployer.docker import DockerWorkloadPlan
from gpustack_runtime.deployer.docker import _LABEL_COMPONENT, _LABEL_COMPONENT_NAME
from requests.exceptions import RequestException
from typing import NamedTuple

from gpustack.schemas.cache_services import CACHE_SERVICE_WORKLOAD_TYPE
from gpustack.utils.docker_cache import (
    DOCKER_CACHE_HOST_TRANSFER,
    DOCKER_CACHE_TRANSFER_LABEL,
)
from gpustack.worker.docker_daemon import DOCKER_DAEMON_ID, require_docker_daemon

ASSIGNED_GPUS = "gpustack.ai/assigned-nvidia-gpus"
DOCKER_GPU_SLICE_LABEL = "gpustack.ai/docker-gpu-slice"
DOCKER_SLICE_BROKER_NAME = "gpu-slice-hostpid"
DOCKER_SLICE_BROKER_DIRECTORY = "/run/gpustack-slice-hostpid"
_DEVICE_POLICY = "gpustack.ai/docker-device-allocation"
_RDMA_DEVICE_DIR = PurePosixPath("/dev/infiniband")
logger = logging.getLogger(__name__)


class DockerCacheInventory(NamedTuple):
    protected: bool
    unisolated_cache: bool
    host_transfer_ids: list[int]


def docker_slice_opted_in() -> bool:
    return bool(os.getenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", "").strip())


def read_docker_cache_inventory(daemon_id=None):
    """Read Docker's live container labels, independent of Server cache rows."""
    if daemon_id is None and not DockerDeployer.is_supported():
        return None
    client = DockerDeployer._get_client(timeout=3)
    if client is None:
        return None
    try:
        if daemon_id is not None and client.info().get("ID") != daemon_id:
            return None
        return docker_cache_inventory_on(client)
    except (docker.errors.DockerException, RequestException):
        return None
    finally:
        client.close()


def docker_cache_inventory_on(client):
    """Inspect the Engine used to create and start these containers."""
    if client is None:
        return None
    try:
        # Include older cache workloads without a component label in the same
        # Engine snapshot as new RUN containers, including those awaiting start.
        records = client.api.containers(all=True)
    except (docker.errors.DockerException, RequestException):
        return None
    return docker_cache_inventory(records, docker_slice_opted_in())


def docker_cache_inventory(records, opted_in: bool) -> DockerCacheInventory:
    protected = opted_in
    unisolated_cache = False
    transfer_ids = set()
    for record in records:
        labels = record.get("Labels") or {}
        if labels.get(_LABEL_COMPONENT) not in (None, "", "run"):
            # Pause and restart helpers inherit the workload's cache labels.
            continue
        if (
            labels.get(DOCKER_GPU_SLICE_LABEL) == "true"
            or labels.get(_LABEL_COMPONENT_NAME) == DOCKER_SLICE_BROKER_NAME
            or any(
                mount.get("Destination") == DOCKER_SLICE_BROKER_DIRECTORY
                for mount in record.get("Mounts") or []
            )
        ):
            # Keep the node in CPU cache mode until all slice workloads are gone,
            # including when the operator removes the opt-in before stopping them.
            protected = True
        if labels.get("type") != CACHE_SERVICE_WORKLOAD_TYPE:
            continue
        if labels.get(_DEVICE_POLICY) != "cpu":
            unisolated_cache = True
            continue
        instance_id = labels.get("cache-service-instance-id", "")
        if (
            labels.get(DOCKER_CACHE_TRANSFER_LABEL) == DOCKER_CACHE_HOST_TRANSFER
            and record.get("State") == "running"
            and instance_id.isdecimal()
        ):
            transfer_ids.add(int(instance_id))
    return DockerCacheInventory(protected, unisolated_cache, sorted(transfer_ids))


def remove_unstarted_docker_containers(containers):
    """Clean up only the containers created by a rejected launch."""
    for container in containers:
        if container.status != "created":
            continue
        try:
            container.remove()
        except docker.errors.NotFound:
            continue
        except (docker.errors.DockerException, RequestException):
            logger.warning("Could not remove a Docker container after launch failed")


def _check_gpu_cache_launch(inventory):
    if inventory is None or inventory.protected:
        raise OperationError(
            "A GPU-enabled cache cannot start on a Docker GPU slicing Worker"
        )


def _uses_gpu_cache_launch_fence(plan) -> bool:
    return (plan.labels or {}).get("type") == CACHE_SERVICE_WORKLOAD_TYPE and any(
        set(container.resources or {}) - {"cpu", "memory"}
        for container in plan.containers
    )


def _exposes_devices(path, allow_other):
    path = PurePosixPath(path or ".")
    if path in (PurePosixPath("/"), PurePosixPath("/dev")):
        return True
    if not path.is_relative_to("/dev"):
        return False
    if allow_other:
        return path.parts[2].startswith("nvidia") or path.parts[2] in ("char", "block")
    return not path.is_relative_to("/dev/shm")


def _device_mount(mount, allow_other):
    for side in ("Source", "Target"):
        if _exposes_devices(mount.get(side), allow_other):
            return True
    return False


def _keep_device_mapping(mapping, allow_other, allow_rdma):
    paths = [PurePosixPath(path) for path in mapping.split(":")[:2]]
    if allow_rdma:
        return all(
            path.is_relative_to(_RDMA_DEVICE_DIR) and ".." not in path.parts
            for path in paths
        )
    return allow_other and not any(_exposes_devices(path, True) for path in paths)


def _allocation_label(assignment):
    return "other-accelerator" if assignment is None else ",".join(assignment) or "cpu"


def _foreign_request(request):
    driver = request.get("Driver")
    if driver == "cdi":
        ids = request.get("DeviceIDs") or []
        return bool(ids) and all("/" in i and not i.startswith("nvidia.") for i in ids)
    return bool(driver and driver != "nvidia")


class AllocatedDockerDeployer(DockerDeployer):
    _expected_daemon_id = None

    def __init__(self, assignments):
        super().__init__()
        self.assignments = assignments

    def _check_expected_daemon(self):
        if self._expected_daemon_id is not None:
            require_docker_daemon(self._client, self._expected_daemon_id)

    def _create(self, workload):
        self._expected_daemon_id = (workload.labels or {}).get(DOCKER_DAEMON_ID)
        self._check_expected_daemon()
        super()._create(workload)

    def _get_image(self, image, policy=None, running_envs=None):
        resolved = super()._get_image(image, policy, running_envs)
        self._check_expected_daemon()
        return resolved

    def _prepare_mirrored_deployment(self):
        super()._prepare_mirrored_deployment()
        mirror = self._mutate_create_options

        def configure(options):
            result = mirror(options)
            name = result["name"]
            if name not in self.assignments:
                return result
            assignment = self.assignments[name]
            other = assignment is None
            uuids = assignment or ()
            visible = ",".join(uuids)
            runtime = result.get("runtime") if other else None
            if not runtime or runtime == "nvidia":
                runtime = "nvidia" if uuids else "runc"
            devices = [
                mapping
                for mapping in result.get("devices") or []
                if _keep_device_mapping(mapping, other, bool(uuids))
            ]
            result.update(
                privileged=False,
                devices=devices,
                cap_add=["IPC_LOCK"] if uuids and devices else [],
                mounts=[
                    m for m in result.get("mounts") or [] if not _device_mount(m, other)
                ],
                runtime=runtime,
                device_requests=(
                    [
                        docker.types.DeviceRequest(
                            driver="nvidia",
                            device_ids=list(uuids),
                            capabilities=[["gpu"]],
                        )
                    ]
                    if uuids
                    else [
                        r
                        for r in result.get("device_requests") or []
                        if other and _foreign_request(r)
                    ]
                ),
            )
            result.setdefault("environment", {}).update(
                NVIDIA_VISIBLE_DEVICES=visible or "void",
                CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(len(uuids))),
            )
            result["labels"] = {
                **(result.get("labels") or {}),
                _DEVICE_POLICY: _allocation_label(assignment),
            }
            return result

        self._mutate_create_options = configure

    def _start_containers(self, container, force=True):
        # Runtime may return an existing named container without preparing it.
        containers = container if isinstance(container, list) else [container]
        for item in containers:
            if item.name in self.assignments:
                expected = _allocation_label(self.assignments[item.name])
                if (item.labels or {}).get(_DEVICE_POLICY) != expected:
                    raise OperationError(
                        "Existing Docker container has a different GPU assignment"
                    )
        if self._expected_daemon_id is not None:
            for item in containers:
                self._check_expected_daemon()
                super()._start_containers(item, force)
        else:
            super()._start_containers(container, force)


class GPUCacheDockerDeployer(AllocatedDockerDeployer):
    """Gate cache startup after its GPU-enabled RUN container is visible."""

    def __init__(self, assignments):
        super().__init__(assignments)
        self._created_containers = []

    def _upload_ephemeral_files(self, container_spec, container):
        self._created_containers.append(container)
        super()._upload_ephemeral_files(container_spec, container)

    def _create(self, workload):
        try:
            super()._create(workload)
        except Exception:
            remove_unstarted_docker_containers(self._created_containers)
            raise

    def _start_containers(self, container, force=True):
        if isinstance(container, list) and container:
            # The Runtime may have returned a named container that already
            # existed. Its labels still have to make it visible to the slice gate.
            if any(
                (item.labels or {}).get("type") != CACHE_SERVICE_WORKLOAD_TYPE
                or (item.labels or {}).get(_LABEL_COMPONENT) != "run"
                for item in container
            ):
                raise OperationError("Could not verify GPU cache RUN container labels")
            _check_gpu_cache_launch(docker_cache_inventory_on(self._client))
        super()._start_containers(container, force)


def _as_docker_plan(workload, expected_daemon_id):
    if isinstance(workload, DockerWorkloadPlan):
        return workload
    if type(workload) is WorkloadPlan and DockerDeployer.is_supported():
        return DockerWorkloadPlan(**vars(workload))
    if expected_daemon_id is not None:
        raise OperationError("Docker GPU workload requires the Docker deployer")
    return None


def create_workload(workload: WorkloadPlan):
    """Create model and auxiliary containers with only their assigned devices."""
    expected_daemon_id = (workload.labels or {}).get(DOCKER_DAEMON_ID)
    docker_plan = _as_docker_plan(workload, expected_daemon_id)
    if docker_plan is None:
        return runtime_create_workload(workload)
    nvidia_key = envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY.get("cuda")
    uuids = (workload.labels or {}).get(ASSIGNED_GPUS)
    opt_in = docker_slice_opted_in()
    plan = deepcopy(docker_plan)
    guard_gpu_cache = _uses_gpu_cache_launch_fence(plan)
    if guard_gpu_cache:
        _check_gpu_cache_launch(read_docker_cache_inventory())
    assignments = {}
    for index, container in enumerate(plan.containers):
        resources = container.resources or {}
        if nvidia_key in resources:
            if not uuids:
                if opt_in or expected_daemon_id is not None:
                    raise OperationError(
                        "Docker GPU workloads on this slice Worker need assigned NVIDIA UUIDs"
                    )
                continue
            assigned = tuple(uuids.split(","))
            # The vLLM Ray head and engine share their original resource map.
            container.resources = copy(resources)
            del container.resources[nvidia_key]
        elif set(resources) - {"cpu", "memory"}:
            if not opt_in:
                continue
            assigned = None
        else:
            assigned = ()
        profile = container.profile or ContainerProfileEnum.RUN
        assignments[f"{plan.name}-{profile.lower()}-{index}"] = assigned
        if container.execution is None:
            container.execution = ContainerExecution()
        container.execution.privileged = False
        # INIT containers do not go through Runtime's RUN mirroring hook.
        if profile == ContainerProfileEnum.INIT:
            if assigned:
                raise OperationError(
                    "Docker GPU init container requires a dedicated device allocation"
                )
            names = {"NVIDIA_VISIBLE_DEVICES": "void", "CUDA_VISIBLE_DEVICES": ""}
            container.envs = [
                e for e in container.envs or [] if e.name not in names
            ] + [ContainerEnv(name=k, value=v) for k, v in names.items()]
            del assignments[f"{plan.name}-{profile.lower()}-{index}"]
    if not assignments and not guard_gpu_cache and expected_daemon_id is None:
        return runtime_create_workload(plan)
    deployer_type = (
        GPUCacheDockerDeployer if guard_gpu_cache else AllocatedDockerDeployer
    )
    deployer = deployer_type(assignments)
    try:
        return deployer.create(plan, async_mode=False)
    finally:
        if deployer._client is not None:
            deployer._client.close()
