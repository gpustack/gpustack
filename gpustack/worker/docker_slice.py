"""Launch opt-in NVIDIA Docker slices with the bundled HAMi-core libraries."""

import io
import logging
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
from collections.abc import Callable, Iterable
from typing import Any
from uuid import uuid4

from cachetools.func import ttl_cache
import docker
from gpustack_runtime.deployer import (
    Container,
    ContainerExecution,
    ContainerMount,
    ContainerMountModeEnum,
    ContainerProfileEnum,
    ContainerRestartPolicyEnum,
    DockerDeployer,
    OperationError,
)
from gpustack_runtime.deployer.docker import _LABEL_COMPONENT, _LABEL_COMPONENT_NAME
from requests.exceptions import RequestException

from gpustack.schemas.workers import GPUDeviceStatus
from gpustack.worker.docker_daemon import DOCKER_DAEMON_ID, require_docker_daemon
from gpustack.worker.docker_devices import (
    DOCKER_GPU_SLICE_LABEL,
    DOCKER_SLICE_BROKER_DIRECTORY,
    DOCKER_SLICE_BROKER_NAME,
    docker_cache_inventory_on,
)

logger = logging.getLogger(__name__)
_LAUNCH_ATTEMPT_LABEL = "gpustack.ai/docker-slice-launch-attempt"
_LIBRARY_DIRECTORY = Path("/usr/local/share/gpustack/docker-slice")
_SLICE_LIBRARIES = {
    major: _LIBRARY_DIRECTORY / f"libvgpu-cuda-{major}.so" for major in ("12", "13")
}
_HOSTPID_BROKER = _LIBRARY_DIRECTORY / "hostpid-broker"
_RUNNER_DIRECTORY = PurePosixPath("/opt/gpustack-docker-slice")
_BROKER_DIRECTORY = DOCKER_SLICE_BROKER_DIRECTORY
_BROKER_CONTAINER_NAME = DOCKER_SLICE_BROKER_NAME
_BROKER_UID_GID = 65535
_BROKER_ENTRYPOINT = str(_RUNNER_DIRECTORY / "hostpid-broker")
SLICE_ENTRYPOINT = str(_RUNNER_DIRECTORY / "start")
_GPU_UUID_PATTERN = re.compile(
    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I
)

_RUNNER_SCRIPT = r'''#!/bin/sh
set -eu

# Use the actual Runner, since nvidia-smi reports the host driver's CUDA level.
unset LD_PRELOAD
unset CUDA_DEVICE_MEMORY_SHARED_CACHE
gpu_uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits)
if [ "$gpu_uuid" != "$GPUSTACK_SLICE_GPU_UUID" ]; then
    echo 'Docker GPU slice: Runner does not expose only the assigned GPU' >&2
    exit 1
fi
cuda_major=$(python -c 'import torch; print((torch.version.cuda or "").split(".")[0])')
case "$cuda_major" in
    12|13) ;;
    *) echo 'Docker GPU slice: Runner requires PyTorch built with CUDA 12 or 13' >&2; exit 1 ;;
esac
cache=$(mktemp -d /tmp/gpustack-docker-slice.XXXXXXXX)
export CUDA_DEVICE_MEMORY_SHARED_CACHE="$cache/usage.cache"
export LD_PRELOAD="/opt/gpustack-docker-slice/libvgpu-cuda-$cuda_major.so"
export CUDA_REDIRECT="$LD_PRELOAD"
if ! LIBCUDA_LOG_LEVEL=2 python - <<'PY' 2>"$cache/probe.log"
import os
from pathlib import Path
import torch

if os.environ['LD_PRELOAD'] not in Path('/proc/self/maps').read_text():
    raise SystemExit('Docker GPU slice: HAMi-core was not loaded')
if torch.cuda.device_count() != 1:
    raise SystemExit('Docker GPU slice: CUDA did not enumerate exactly one device')
probe = torch.ones(1, device='cuda:0')
torch.cuda.synchronize()
_, total = torch.cuda.mem_get_info()
expected = int(os.environ['CUDA_DEVICE_MEMORY_LIMIT_0'])
if total != expected or torch.cuda.get_device_properties(0).total_memory != expected:
    raise SystemExit('Docker GPU slice: CUDA did not report the assigned memory quota')
PY
then
    cat "$cache/probe.log" >&2
    exit 1
fi
rm -f "$cache/probe.log"
exec "$@"
'''


class DockerSliceLaunchCancelled(OperationError):
    """The instance stopped authorizing this Docker slice launch."""


def configure_slice_engine_arguments(
    arguments: list[str], compute_percent: int
) -> list[str]:
    """Set vLLM's budget relative to the slice and require eager SM accounting."""
    configured = []
    tokens = iter(arguments)
    for token in tokens:
        flag, delimiter, _ = token.partition("=")
        flag = flag.replace("_", "-")
        if flag in (
            "--config",
            "--kv-cache-memory",
            "--kv-cache-memory-bytes",
            "--num-gpu-blocks-override",
        ):
            raise OperationError(
                "Docker GPU slice requires the managed vLLM memory budget"
            )
        if flag in ("--gpu-memory-utilization", "--device-memory-utilization"):
            if not delimiter:
                value = next(tokens, "")
                if not value or value.startswith("--"):
                    raise OperationError(
                        "Docker GPU slice found an invalid vLLM budget"
                    )
            continue
        if compute_percent < 100 and flag in ("--enforce-eager", "--no-enforce-eager"):
            continue
        configured.append(token)
    configured.append("--gpu-memory-utilization=0.9")
    if compute_percent < 100:
        configured.append("--enforce-eager")
    return configured


def verified_docker_slice_gpu_uuids(devices: Iterable[GPUDeviceStatus]) -> set[str]:
    """Return detected CUDA devices approved by the operator after a local test."""
    approved = {
        uuid.strip()
        for uuid in os.getenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", "").split(",")
        if uuid.strip()
    }
    if not approved or not _docker_slice_runtime_available():
        return set()
    return {
        device.uuid
        for device in devices
        if device.type == "cuda"
        and device.uuid in approved
        and _GPU_UUID_PATTERN.fullmatch(device.uuid)
    }


@ttl_cache(maxsize=1, ttl=60)
def _docker_slice_runtime_available() -> bool:
    if sys.platform != "linux" or not all(
        path.is_file() and os.access(path, os.R_OK)
        for path in (*_SLICE_LIBRARIES.values(), _HOSTPID_BROKER)
    ):
        return False
    client = DockerDeployer._get_client(timeout=3)
    if client is None:
        return False
    try:
        return DockerDeployer.is_supported() and "nvidia" in client.info().get(
            "Runtimes", {}
        )
    except docker.errors.DockerException:
        return False
    finally:
        client.close()


def _slice_mount_allowed(mount: dict[str, Any]) -> bool:
    protected = (
        PurePosixPath("/dev"),
        PurePosixPath("/proc"),
        PurePosixPath("/sys"),
        PurePosixPath("/run"),
        PurePosixPath("/var/run"),
        PurePosixPath("/etc/ld.so.preload"),
        _RUNNER_DIRECTORY,
    )
    paths = [mount["Target"]]
    source = mount.get("Source") or ""
    if mount.get("Type") == "bind" or source.startswith("/"):
        paths.append(source)
    for raw in paths:
        path = PurePosixPath("/" + raw.lstrip("/"))
        if (
            not raw.startswith("/")
            or ".." in path.parts
            or path == PurePosixPath("/tmp")
        ):
            return False
        if any(path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
            return False
    return True


def _slice_mounts(mounts, model_paths):
    kept = [mount for mount in mounts if _slice_mount_allowed(mount)]
    tmp = PurePosixPath("/tmp")
    for path in sorted({PurePosixPath(p) for p in model_paths if p}):
        # Docker resolves nested mounts using the most specific container target.
        parent = max(
            (m for m in mounts if path.is_relative_to(m["Target"])),
            key=lambda m: len(PurePosixPath(m["Target"]).parts),
            default=None,
        )
        if parent is None or parent in kept:
            continue
        if PurePosixPath(parent["Target"]) != tmp:
            raise OperationError(
                f"Docker GPU slice model path {path} uses a protected mount; "
                "bind the model separately from an allowed host directory"
            )
        if path == tmp or ".." in path.parts:
            raise OperationError(
                "Docker GPU slice requires a model path inside a dedicated /tmp subdirectory"
            )
        if any(path.is_relative_to(m["Target"]) for m in kept):
            continue
        if parent.get("Type") != "bind" or not parent.get("Source"):
            raise OperationError(
                f"Bind the model path {path} separately for the Docker GPU slice"
            )
        model_mount = docker.types.Mount(
            type="bind",
            source=str(PurePosixPath(parent["Source"]) / path.relative_to(tmp)),
            target=str(path),
            read_only=bool(parent.get("ReadOnly")),
        )
        if not _slice_mount_allowed(model_mount):
            raise OperationError(
                f"Docker GPU slice model path {path} uses a protected mount"
            )
        kept.append(model_mount)
    return kept


def configure_slice_create_options(
    options: dict[str, Any],
    gpu_uuid: str,
    memory_bytes: int,
    compute_percent: int,
    *,
    model_paths=(),
) -> dict[str, Any]:
    """Replace device access after Runtime applies the Worker's mirrored options."""
    if not _GPU_UUID_PATTERN.fullmatch(gpu_uuid):
        raise OperationError("Docker GPU slice requires a physical NVIDIA GPU UUID")
    if memory_bytes <= 0 or not 1 <= compute_percent <= 100:
        raise OperationError(
            "Docker GPU slice allocation has an invalid resource quota"
        )
    options.pop("devices", None)
    options.pop("cap_add", None)
    options.pop("pid_mode", None)
    options.update(
        privileged=False,
        runtime="nvidia",
        device_requests=[
            docker.types.DeviceRequest(
                driver="nvidia", device_ids=[gpu_uuid], capabilities=[["gpu"]]
            )
        ],
        mounts=_slice_mounts(options.get("mounts") or [], model_paths),
    )
    options.setdefault("environment", {}).update(
        NVIDIA_VISIBLE_DEVICES=gpu_uuid,
        NVIDIA_DRIVER_CAPABILITIES="compute,utility",
        CUDA_VISIBLE_DEVICES="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_DEVICE_MEMORY_LIMIT_0=str(memory_bytes),
        CUDA_DEVICE_SM_LIMIT_0=str(compute_percent),
        GPU_CORE_UTILIZATION_POLICY="force",
        CUDA_DISABLE_CONTROL="false",
        LD_PRELOAD="",
        GPUSTACK_SLICE_GPU_UUID=gpu_uuid,
    )
    return options


def _slice_archive(broker: bool = False) -> bytes:
    if broker:
        files = {"hostpid-broker": (0o555, _HOSTPID_BROKER.read_bytes())}
    else:
        files = {"start": (0o555, _RUNNER_SCRIPT.encode())}
        for major, path in _SLICE_LIBRARIES.items():
            files[f"libvgpu-cuda-{major}.so"] = (0o444, path.read_bytes())

    data = io.BytesIO()
    folder = str(_RUNNER_DIRECTORY).lstrip("/")
    with tarfile.open(fileobj=data, mode="w") as archive:
        directory = tarfile.TarInfo(folder)
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        if broker:
            # Engine extracts into the broker's writable volume before start.
            # Other containers mount the same volume read-only.
            socket_dir = tarfile.TarInfo(_BROKER_DIRECTORY.lstrip("/") + "/ipc")
            socket_dir.type = tarfile.DIRTYPE
            socket_dir.uid = socket_dir.gid = _BROKER_UID_GID
            socket_dir.mode = 0o755
            archive.addfile(socket_dir)
        for name, (mode, content) in files.items():
            entry = tarfile.TarInfo(f"{folder}/{name}")
            entry.mode = mode
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    return data.getvalue()


class DockerSliceDeployer(DockerDeployer):
    """Use the pinned Docker Runtime lifecycle with a constrained Runner creation."""

    _model_paths = ()

    def __init__(
        self,
        gpu_uuid: str,
        memory_bytes: int,
        compute_percent: int,
        check_authority: Callable[[], None],
        *,
        model_paths=(),
    ):
        super().__init__()
        self._slice_options = (gpu_uuid, memory_bytes, compute_percent)
        self._check_authority = check_authority
        self._model_paths = model_paths
        self._uploaded_containers = []

    def _create(self, workload):
        self._expected_daemon_id = (workload.labels or {}).get(DOCKER_DAEMON_ID)
        require_docker_daemon(self._client, self._expected_daemon_id)
        if len(workload.containers) != 1:
            raise OperationError("A Docker GPU slice requires one inference container")
        runner = workload.containers[0]
        runner.mounts = [
            *(runner.mounts or []),
            ContainerMount(
                path=_BROKER_DIRECTORY,
                volume=_BROKER_CONTAINER_NAME,
                mode=ContainerMountModeEnum.ROX,
            ),
        ]
        broker = Container(
            name=_BROKER_CONTAINER_NAME,
            image=workload.pause_image,
            profile=ContainerProfileEnum.RUN,
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            execution=ContainerExecution(command=[_BROKER_ENTRYPOINT]),
            mounts=[
                ContainerMount(path=_BROKER_DIRECTORY, volume=_BROKER_CONTAINER_NAME)
            ],
        )
        # The runtime uses component index zero for the model's default logs.
        attempt = uuid4().hex
        workload.labels = {
            **(workload.labels or {}),
            DOCKER_GPU_SLICE_LABEL: "true",
            _LAUNCH_ATTEMPT_LABEL: attempt,
        }
        workload.containers = [runner, broker]
        try:
            super()._create(workload)
        except Exception:
            self._rollback_containers(attempt)
            raise

    def _rollback_containers(self, attempt):
        # Runtime may adopt existing containers by name or lose a create/start
        # response. The unique label identifies even helpers created by this call.
        try:
            require_docker_daemon(self._client, self._expected_daemon_id)
            containers = self._client.containers.list(
                all=True,
                filters={"label": f"{_LAUNCH_ATTEMPT_LABEL}={attempt}"},
                ignore_removed=True,
            )
            # Stop autoheal first and release the shared pause namespace last.
            priority = {"unhealthy-restart": 0, "pause": 2}
            containers.sort(
                key=lambda c: priority.get(c.labels.get(_LABEL_COMPONENT), 1)
            )
            for container in containers:
                require_docker_daemon(self._client, self._expected_daemon_id)
                try:
                    container.remove(force=True)
                except docker.errors.NotFound:
                    continue
                except (docker.errors.DockerException, RequestException):
                    logger.warning(
                        "Could not roll back Docker slice container %s",
                        container.id,
                        exc_info=True,
                    )
        except (OperationError, docker.errors.DockerException, RequestException):
            logger.warning(
                "Could not complete Docker slice rollback on the original daemon",
                exc_info=True,
            )

    def _prepare_mirrored_deployment(self):
        super()._prepare_mirrored_deployment()
        mirror = self._mutate_create_options

        def configure(options):
            component = (options.get("labels") or {}).get(_LABEL_COMPONENT_NAME)
            broker_mounts = [
                mount
                for mount in (options.get("mounts") or [])
                if mount["Target"] == _BROKER_DIRECTORY
            ]
            if len(broker_mounts) != 1:
                raise OperationError("Docker GPU slice needs its own PID broker volume")
            if component == _BROKER_CONTAINER_NAME:
                options.pop("group_add", None)
                options.update(
                    runtime="runc",
                    pid_mode="host",
                    network_mode="none",
                    ipc_mode="private",
                    privileged=False,
                    user=f"{_BROKER_UID_GID}:{_BROKER_UID_GID}",
                    cap_drop=["ALL"],
                    security_opt=["no-new-privileges:true"],
                    healthcheck={"test": ["NONE"]},
                    mounts=broker_mounts,
                    environment={"NVIDIA_VISIBLE_DEVICES": "void", "LD_PRELOAD": ""},
                )
                return options
            configured = configure_slice_create_options(
                mirror(options), *self._slice_options, model_paths=self._model_paths
            )
            configured["mounts"].extend(broker_mounts)
            return configured

        self._mutate_create_options = configure

    def _get_image(self, image, policy=None, running_envs=None):
        resolved = super()._get_image(image, policy, running_envs)
        # Resolving the image may have pulled it; revalidate just before create.
        self._check_authority()
        require_docker_daemon(self._client, self._expected_daemon_id)
        return resolved

    def _upload_ephemeral_files(self, container_spec, container):
        super()._upload_ephemeral_files(container_spec, container)
        broker = container_spec.name == _BROKER_CONTAINER_NAME
        if not container.put_archive(path="/", data=_slice_archive(broker)):
            raise OperationError("Failed to install HAMi-core in Docker Runner")
        self._uploaded_containers.append(container)

    def _start_containers(self, container, force=True):
        if isinstance(container, list) and container:
            self._check_authority()
            if (
                len(container) != 2
                or container != self._uploaded_containers
                or any(item.status != "created" for item in container)
            ):
                raise OperationError("Refusing to start an unprepared Docker GPU slice")
            inventory = docker_cache_inventory_on(self._client)
            if inventory is None:
                raise OperationError(
                    "Could not verify cache isolation on this Docker Engine"
                )
            if inventory.unisolated_cache:
                raise OperationError(
                    "A Docker GPU slice cannot start alongside a GPU-enabled cache"
                )
            runner, broker = container
            require_docker_daemon(self._client, self._expected_daemon_id)
            super()._start_containers(broker, force=False)
            self._check_authority()
            require_docker_daemon(self._client, self._expected_daemon_id)
            super()._start_containers(runner, force=False)
            return
        if not isinstance(container, list):
            require_docker_daemon(self._client, self._expected_daemon_id)
        super()._start_containers(container, force)
