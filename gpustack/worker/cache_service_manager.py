import asyncio
import logging
import os
import re
import shlex
import socket
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import httpx
import msgpack
import zmq

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerProfileEnum,
    ContainerResources,
    ContainerRestartPolicyEnum,
    WorkloadPlan,
    WorkloadStatusStateEnum,
    delete_workload,
    get_workload,
)
from gpustack_runtime.detector import detect_backend, detect_devices
from gpustack_runtime.detector.ascend import get_ascend_cann_variant
from gpustack_runtime.envs import (
    GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY,
    to_bool,
)

from gpustack import envs
from gpustack.api.exceptions import NotFoundException
from gpustack.client import ClientSet
from gpustack.config import registration
from gpustack.config.config import Config
from gpustack.schemas.cache_providers import (
    CPU_BACKEND,
    CUSTOM_VERSION,
    DEFAULT_PORT_NAME,
    CacheProvider,
    CacheProviderComponent,
    CacheProviderHealthCheck,
    CacheProviderVersionConfig,
    render_argument,
    render_l2_adapter,
    resolved_field_values,
)
from gpustack.schemas.cache_service_resources import cache_service_resource_claim
from gpustack.schemas.cache_services import (
    CacheServiceInstance,
    CacheServiceInstanceUpdate,
    CacheServicePublic,
    CacheServiceStateEnum,
    cache_service_spec_digest,
)
from gpustack.server.bus import Event, EventType
from gpustack.worker.cache_provider_manager import CacheProviderManager
from gpustack.worker.provisioning import run_provisioning
from gpustack.worker.port_reservations import WorkerPortReservations
from gpustack.worker.cache_service_logs import (
    CacheServiceLogManager,
    LogWriterBusyError,
    provision_log_path,
)
from gpustack.worker.log_sources import CappedLogWriter
from gpustack.utils import network
from gpustack.utils.command import (
    drop_empty_flag_values,
    extract_flag_arguments,
    merge_flag_arguments,
)
from gpustack.utils.config import apply_registry_override_to_image
from gpustack.utils.runtime import transform_workload_plan

logger = logging.getLogger(__name__)

HEALTH_PROBE_TIMEOUT_SECONDS = 2

MP_PING_OPERATION_ID = 22
"""The MP request id PING is routed by in the current LMCache line (0.5.3+).
The server freezes the integer ids that predate operation-name routing, but
they are release-specific: 0.4.x is 12 and 0.5.0-0.5.2 is 19. A probe must
speak the numbering of the server it probes."""

PROBE_FAILURES_BEFORE_RESTART = 3
"""Consecutive failed probes of a healthy instance before it is restarted.
Three checks span roughly the intervals a busy-but-alive server can miss one
short timeout; a wedged engine misses all of them."""

MIN_MP_PING_ATTEMPT_TIMEOUT_SECONDS = 1.0
"""Floor for a fallback request id. A live server answers in milliseconds, so
a fraction of the probe budget is no usable deadline for a busy one; the id
that is likeliest for the line keeps the full budget."""

ASCEND_DEFAULT_VARIANT = "910b"
"""The generation an Ascend node is served when its SoC matches no known
variant, which is the inference path's own default (see ``_resolve_image``
in worker/backends). Sharing the guess is the point: the cache server and
the engines it serves land on one generation's build."""

MAX_CONSECUTIVE_RESTARTS = 5
"""Consecutive crashes tolerated before the instance is parked in ERROR."""

RESTART_BACKOFF_BASE_SECONDS = 30
RESTART_BACKOFF_MAX_SECONDS = 300

RESTART_COUNT_RESET_SECONDS = 600
"""How long an instance must stay healthy after its last restart before the
consecutive-restart budget is cleared."""

PENDING_START_GRACE_SECONDS = 60
"""How long an instance may stay PENDING before the sync pass re-drives its
start. The start is normally driven by the instance's PENDING event; this
window bounds how long a start that never took effect — a missed event, a
worker restart mid-start, a state write-back that did not reach the server —
keeps the instance stuck."""


def _mp_ping_requests(provider_version: Optional[str]) -> List[Tuple[int, List[Any]]]:
    """The PING framings this release line may route.

    The ids are frozen server-side but were assigned per release, so the
    probe has to speak the server's own numbering; 0.4.x also predates the
    optional instance-id argument, so it takes no payload at all.

    Only the leading ``major.minor[.patch]`` is read, so pre-release and
    build suffixes (``0.5.2-rc1``, ``0.5.4+post1``) keep their line's id.
    A custom image declares no version and may be built on any line, so it
    gets every id a cache server has routed PING by, newest first: the
    server drops an id it does not know without replying, so the first
    answer identifies the line.
    """
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", provider_version or "")
    if match is None:
        return [
            (MP_PING_OPERATION_ID, [None]),
            (19, [None]),
            (12, []),
        ]
    major, minor = int(match.group(1)), int(match.group(2))
    patch = int(match.group(3) or 0)
    if (major, minor) < (0, 5):
        return [(12, [])]
    # 0.5.3 added the q-cache operations ahead of PING and moved it to 22.
    if (major, minor) == (0, 5) and patch < 3:
        return [(19, [None])]
    return [(MP_PING_OPERATION_ID, [None])]


def _probe_mp_ping_endpoint(
    endpoint: str,
    operation_id: int,
    payloads: Sequence[Any] = (),
    timeout: float = HEALTH_PROBE_TIMEOUT_SECONDS,
) -> bool:
    """Send one MP PING and require its response within ``timeout``.

    A TCP connect cannot tell a wedged engine from a busy one: the socket
    stays accepted while the request loop stops consuming. This uses the
    engine's own DEALER frame shape — ``[uid, request id, *payloads]``, all
    MessagePack — and matches the echoed uid, so a server that never
    consumes the request reads as down.

    The response payload is not inspected, only the request it answers.
    """
    client = None
    try:
        client = zmq.Context.instance().socket(zmq.DEALER)
        client.setsockopt(zmq.LINGER, 0)
        client.setsockopt(zmq.RCVTIMEO, int(timeout * 1000))
        client.setsockopt(zmq.SNDTIMEO, int(timeout * 1000))
        uid = 0
        client.connect(endpoint)
        client.send_multipart(
            [
                msgpack.packb(uid),
                msgpack.packb(operation_id),
                *[msgpack.packb(payload) for payload in payloads],
            ]
        )
        frames = client.recv_multipart()
        return bool(frames) and msgpack.unpackb(frames[0]) == uid
    except Exception:
        return False
    finally:
        if client is not None:
            client.close(linger=0)


def _probe_mp_ping(
    host: str,
    port: int,
    operation_id: int,
    payloads: Sequence[Any] = (),
    timeout: float = HEALTH_PROBE_TIMEOUT_SECONDS,
) -> bool:
    """Ping the MP server on ``host:port`` through its request loop."""
    return _probe_mp_ping_endpoint(
        f"tcp://{host}:{port}", operation_id, payloads, timeout=timeout
    )


class CacheServiceManager:
    """
    Runs managed cache service instances on this worker: launches the
    provider's container for each instance scheduled here, and keeps the
    instance's state in sync with the workload and its health probe.
    Rendering inputs (provider, version, config) come from the instance's
    parent cache service.
    """

    _start_lock = threading.Lock()

    @property
    def _worker_id(self) -> int:
        return self._worker_id_getter()

    """
    The ID of current worker.
    """
    _config: Config
    """
    Global configuration.
    """

    @property
    def _clientset(self) -> ClientSet:
        return self._clientset_getter()

    """
    The clientset to access the API server.
    """

    _starting: Set[int]
    """
    IDs of instances whose start is in flight in this process, so the sync
    pass does not re-drive a start that is still running (pulling the
    provider image can take minutes). Guarded by _start_lock.
    """

    _last_start_attempt: Dict[int, datetime]
    """
    When this process last started each instance, so an instance that stays
    PENDING because its start keeps failing to take effect is retried on the
    PENDING_START_GRACE_SECONDS cadence rather than on every sync pass.
    Guarded by _start_lock.
    """

    _cache_service_instance_by_instance_id: Dict[int, CacheServiceInstance]

    _assigned_ports: Dict[int, Tuple[int, ...]]
    """
    Ports allocated in this process, keyed by cache service instance ID.
    Guarded by the shared reservation lock so model and cache starts cannot
    hand out the same port.
    """

    _clientset_getter: Callable[[], ClientSet]
    _worker_id_getter: Callable[[], int]

    def __init__(
        self,
        worker_id_getter: Callable[[], int],
        worker_ip_getter: Callable[[], str],
        clientset_getter: Callable[[], ClientSet],
        cfg: Config,
        provider_catalog: CacheProviderManager,
        port_reservations: Optional[WorkerPortReservations] = None,
    ):
        self._worker_id_getter = worker_id_getter
        # The detected address, which only the worker holds: the config
        # field carries a user override and is empty otherwise.
        self._worker_ip_getter = worker_ip_getter
        self._clientset_getter = clientset_getter
        self._config = cfg
        # The catalog comes from the server: an admin may have replaced the
        # packaged declarations with a document of their own.
        self._provider_catalog = provider_catalog

        self._port_reservations = port_reservations or WorkerPortReservations()
        self._assigned_ports = self._port_reservations.cache_ports
        self._cache_service_instance_by_instance_id = {}
        self._starting = set()
        self._last_start_attempt = {}
        self._start_tokens: Dict[int, threading.Event] = {}
        self._last_health_check: Dict[int, datetime] = {}
        self._probe_failures: Dict[int, int] = {}
        self._logs = CacheServiceLogManager(cfg.log_dir)

    async def watch_cache_service_instances_event(self):
        """
        Loop to watch cache service instances' event and handle.
        """
        logger.info("Watching cache service instances event.")
        while True:
            try:
                await self._clientset.cache_service_instances.awatch(
                    callback=self._handle_cache_service_instance_event
                )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error watching cache service instances: {e}")
                await asyncio.sleep(5)

    def _handle_cache_service_instance_event(self, event: Event):
        """
        Handle cache service instance events.

        Args:
            event: The cache service instance event to handle.
        """
        instance = CacheServiceInstance.model_validate(event.data)
        if instance.worker_id != self._worker_id:
            return

        logger.trace(
            f"Received event: {str(event.type)}, instance id: {instance.id}, "
            f"cache service id: {instance.cache_service_id}, "
            f"state: {str(instance.state)}"
        )

        if event.type == EventType.DELETED:
            self._stop_cache_service_instance(instance)
            return

        with self._start_lock:
            self._cache_service_instance_by_instance_id[instance.id] = instance
        if instance.state == CacheServiceStateEnum.PENDING:
            self._schedule_start(instance)

    def _schedule_start(self, instance: CacheServiceInstance):
        """
        Run the blocking workload creation off the watch event loop.
        Without a running loop (direct invocation), run inline. A start
        already in flight for this instance is not started a second time.
        """
        if not self._claim_start(instance.id):
            logger.debug(
                f"Skipped starting cache service instance {instance.id}: "
                "a start is already in flight"
            )
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._start_cache_service_instance(instance)
            return
        loop.run_in_executor(None, self._start_cache_service_instance, instance)

    def _claim_start(self, instance_id: int) -> bool:
        """Mark a start as in flight; False when one already is."""
        with CacheServiceManager._start_lock:
            if instance_id in self._starting:
                return False
            self._starting.add(instance_id)
            self._start_tokens[instance_id] = threading.Event()
            self._last_start_attempt[instance_id] = datetime.now(timezone.utc)
            return True

    def _release_start(self, instance_id: int):
        with CacheServiceManager._start_lock:
            self._starting.discard(instance_id)
            self._start_tokens.pop(instance_id, None)

    def _forget_start(self, instance_id: int):
        with CacheServiceManager._start_lock:
            self._starting.discard(instance_id)
            self._last_start_attempt.pop(instance_id, None)

    # TODO: Unify launch validation, cancellation and teardown ordering with
    # model instances in the shared workload lifecycle.
    def _start_cache_service_instance(self, instance: CacheServiceInstance):
        """
        Start the managed cache server container for a cache service
        instance.

        Args:
            instance: The cache service instance to start.
        """
        with self._start_lock:
            self._cache_service_instance_by_instance_id[instance.id] = instance
            cancelled = self._start_tokens.setdefault(instance.id, threading.Event())
            self._starting.add(instance.id)
        try:
            cache_service, provider, version_config, resolved_version, source_image = (
                self._resolve_launch(instance)
            )
            if not self._reservation_ready(instance, cache_service, provider):
                return

            log_path = self._prepare_launch_log(instance)
            with CappedLogWriter(log_path) as output:
                output.write("Preparing cache server deployment.\n")
            if cancelled.is_set() or not self._update_cache_service_instance(
                instance.id,
                state=CacheServiceStateEnum.STARTING,
                healthy=False,
                state_message="",
            ):
                return
            # Starting is idempotent: a stale workload left over from a
            # previous run of this instance (crash, manual restart) is removed
            # first, so restart and first start share this code path.
            deployment_metadata = instance.get_deployment_metadata()
            try:
                delete_workload(
                    deployment_metadata.name,
                )
            except Exception as e:
                # The workload may not exist yet.
                logger.debug(
                    f"Skipped deleting workload {deployment_metadata.name} "
                    f"before start: {e}"
                )
            self._release_ports(instance.id)

            component_spec = provider.get_component(instance.component or "")
            config_fields = (
                cache_service.config.fields if cache_service.config else None
            )
            component = instance.component or ""
            ports = self._allocate_ports(
                instance, provider.enabled_port_names(component, config_fields)
            )
            # {{port}} and {{metrics_port}} address the allocation by
            # role, which is the spelling a template outside the component
            # (a version's launch slot, an engine's injection) has to use.
            port = ports.get(provider.address_port_name(component))
            metrics_name = provider.metrics_port_name(component)
            metrics_port = ports.get(metrics_name) if metrics_name else None
            params = self._build_template_params(
                cache_service, provider, port, metrics_port
            )
            # The same ports by the names the component gave them. One the
            # configuration did not ask for resolves empty, so a flag
            # carrying it drops with its value. The .url form is what a
            # peer on another node would dial.
            worker_ip = self._worker_ip_getter()
            for name in provider.declared_port_names(component):
                value = ports.get(name)
                params[f"ports.{name}"] = value
                params[f"ports.{name}.url"] = (
                    f"{worker_ip}:{value}" if value and worker_ip else None
                )
            # The worker's own IP: a store advertises it to peers (the
            # P2P handshake publishes it as local_hostname), where the
            # bind-address 0.0.0.0 would be useless.
            params["worker_ip"] = self._worker_ip_getter()
            # Dependency addresses the controller stamped at creation
            # (e.g. a master's host:port for a store). Every
            # declared component gets a key either way: an unstamped one
            # resolves empty rather than leaving its placeholder in the
            # command, so the flag holding it drops instead.
            stamped = instance.component_addresses or {}
            for name in provider.components:
                params[f"component.{name}.address"] = stamped.get(name)

            argv, overrides_entrypoint = self._build_launch_argv(
                cache_service, version_config, component_spec, component, params
            )

            # L2 storage config renders after the user-parameters merge so
            # the structured config always wins over a hand-written flag.
            argv, l2_env = self._apply_l2_storage(
                cache_service, provider, component_spec, argv
            )

            env = self._build_env(
                cache_service, version_config, component_spec, params, l2_env
            )

            fallback_registry = registration.determine_default_registry(
                self._config.system_default_container_registry
            )
            image = apply_registry_override_to_image(
                self._config, source_image, fallback_registry
            )
            if not image:
                raise ValueError(
                    f"Failed to resolve image for cache provider "
                    f"{cache_service.provider_name} version {resolved_version}"
                )

            self._prepare_data_dirs(component_spec, params)
            run_container = Container(
                image=image,
                name="default",
                profile=ContainerProfileEnum.RUN,
                # The manager applies restart_on_error, backoff and retry limits.
                restart_policy=ContainerRestartPolicyEnum.NEVER,
                execution=ContainerExecution(
                    privileged=False,
                    command=argv if overrides_entrypoint else None,
                    args=None if overrides_entrypoint else argv,
                ),
                envs=[
                    ContainerEnv(name=name, value=value) for name, value in env.items()
                ],
                resources=(
                    self._gpu_resources()
                    if component_spec is None or component_spec.gpu_access
                    else None
                ),
            )
            workload_plan = WorkloadPlan(
                name=deployment_metadata.name,
                host_network=True,
                host_ipc=self._host_ipc_enabled(cache_service, component_spec),
                containers=[run_container],
                labels=deployment_metadata.labels,
            )
            logger.info(
                f"Creating cache service workload {deployment_metadata.name} "
                f"with image {image} on port {port}"
            )
            if cancelled.is_set() or not self._update_cache_service_instance(
                instance.id,
                ports=ports or None,
                port=port,
            ):
                return
            exit_code = run_provisioning(
                transform_workload_plan(self._config, workload_plan, fallback_registry),
                log_path,
                cancelled,
                debug=self._config.debug,
            )
            if cancelled.is_set():
                return
            if exit_code != 0:
                self._cleanup_failed_provisioning(instance, log_path)
                raise RuntimeError(
                    f"Container provisioning exited with code {exit_code}. "
                    "See the instance startup logs for details."
                )
            self._update_cache_service_instance(
                instance.id,
                state=CacheServiceStateEnum.STARTING,
                state_message="",
            )
            instance.ports = ports or None
            instance.port = port
            instance.state = CacheServiceStateEnum.STARTING
            self._sync_single_cache_service_instance_state(instance, cache_service)
        except LogWriterBusyError:
            # The row stays pending; the periodic start retry waits for the writer
            # to release its files instead of making this a deployment failure.
            logger.debug(f"Waiting for cache instance {instance.id} log writer to stop")
        except Exception as e:
            if cancelled.is_set():
                return
            self._release_ports(instance.id)
            self._update_cache_service_instance(
                instance.id,
                state=CacheServiceStateEnum.ERROR,
                state_message=str(e),
            )
            logger.error(
                f"Failed to start cache service instance {instance.id} "
                f"(service id={instance.cache_service_id}): {e}"
            )
        finally:
            self._finish_start(instance, cancelled)

    def _prepare_launch_log(self, instance):
        if not self._logs.stop(instance.id):
            # Closing the workload also releases a quiet, blocked log stream.
            delete_workload(instance.get_deployment_metadata().name)
        return self._logs.prepare(instance)

    def _reservation_ready(self, instance, cache_service, provider) -> bool:
        """Wait for a matching server claim before starting the container."""
        claim = cache_service_resource_claim(
            cache_service, provider, instance.component
        )
        if claim == instance.computed_resource_claim:
            return True
        if (
            instance.computed_resource_claim is None
            and instance.spec_digest == cache_service_spec_digest(cache_service)
        ):
            self._update_cache_service_instance(
                instance.id,
                state=CacheServiceStateEnum.PENDING,
                state_message="",
                healthy=False,
            )
            return False
        raise ValueError(
            "Cache resource configuration differs from this instance's reservation. "
            "Recreate the instance to apply the current configuration."
        )

    def _cleanup_failed_provisioning(self, instance, log_path):
        """Best-effort teardown of a workload left behind by a failed child."""
        # TODO: Unify retryable final-log draining with model instance teardown.
        # Failed provisioning currently prioritizes stopping the workload.
        try:
            name = instance.get_deployment_metadata().name
            if get_workload(name) is not None:
                self._logs.archive(instance, log_path)
                delete_workload(name)
        except Exception:
            logger.exception("Failed to clean up workload after failed provisioning")

    def _finish_start(self, instance, cancelled):
        if cancelled.is_set():
            # Teardown also runs after the child exits: a runtime may have
            # accepted creation just before cancellation reached it.
            try:
                delete_workload(instance.get_deployment_metadata().name)
            except Exception:
                logger.exception("Failed to clean up cancelled cache deployment")
            else:
                with self._start_lock:
                    self._cache_service_instance_by_instance_id.pop(instance.id, None)
                self._release_ports(instance.id)
                self._logs.remove(instance.id)
        self._release_start(instance.id)

    def _resolve_launch(self, instance: CacheServiceInstance):
        try:
            cache_service = self._clientset.cache_services.get(
                id=instance.cache_service_id
            )
        except NotFoundException:
            raise ValueError(
                f"Parent cache service {instance.cache_service_id} not found."
            )
        provider, catalog_read = self._provider_catalog.lookup(
            cache_service.provider_name
        )
        if provider is None:
            raise ValueError(
                f"Unknown cache provider: {cache_service.provider_name}"
                if catalog_read
                else "Cannot read the cache provider catalog from the server."
            )
        try:
            version = self._resolve_version_config(cache_service, provider)
        except ValueError:
            reread = self._provider_catalog.reread(cache_service.provider_name)
            if reread is None or reread == provider:
                raise
            provider = reread
            version = self._resolve_version_config(cache_service, provider)
        return cache_service, provider, *version

    def _gpu_resources(self) -> ContainerResources:
        """
        Expose every local GPU to the cache server so the CUDA-IPC transfer
        path (LMCache's lmcache_driven mode) can map the KV buffers of the
        co-located engines: importing an IPC handle needs a CUDA context on
        the same device, and a per-node server attaches to engines on any of
        the node's GPUs. Empty on a worker with no detected accelerator, so
        the server stays CPU-only there (auto mode falls back to a host-copy
        transfer).
        """
        resources = ContainerResources()
        backend = detect_backend()
        if isinstance(backend, str) and backend:
            key = GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY.get(backend)
            if key:
                resources[key] = "all"
        return resources

    def _resolve_version_config(
        self,
        cache_service: CacheServicePublic,
        provider: CacheProvider,
    ) -> Tuple[CacheProviderVersionConfig, Optional[str], str]:
        """
        Resolve the (version config, version identifier, container image)
        the instance runs with. The reserved "custom" version keeps the
        provider's run command and env templates but takes the image from
        the service config, so the image must be command-compatible with
        that declaration. Raises ValueError when the catalog or the service
        config cannot serve the request.
        """
        if cache_service.provider_version == CUSTOM_VERSION:
            if not provider.custom_version:
                raise ValueError(
                    f"Cache provider {cache_service.provider_name} does not "
                    f"allow the custom version"
                )
            version_config = provider.custom_version_config()
            if version_config is None:
                raise ValueError(
                    f"Cache provider {cache_service.provider_name} has no "
                    f"default version to template the custom version"
                )
            image = cache_service.config.image if cache_service.config else None
            if not image:
                raise ValueError(
                    f"config.image is required when provider_version is "
                    f"'{CUSTOM_VERSION}'"
                )
            return version_config, CUSTOM_VERSION, image

        version_config, resolved_version = provider.get_version_config(
            cache_service.provider_version
        )
        if version_config is None:
            raise ValueError(
                f"Unknown version '{resolved_version}' for cache provider "
                f"{cache_service.provider_name}"
            )
        backend, runtime_version, variant = self._detect_runtime()
        # Fail fast on an unsupported accelerator: falling back to the
        # plain image (built for another accelerator family) would only
        # crash-loop the container without ever naming the real cause.
        if not version_config.supports_runtime(backend, variant):
            named = f"{backend}-{variant}" if variant else backend
            raise ValueError(
                f"Cache provider {cache_service.provider_name} "
                f"({resolved_version}) has no image for {named} workers; "
                f"scope the service to supported workers via the worker "
                f"selector"
            )
        return (
            version_config,
            resolved_version,
            version_config.resolve_image(backend, runtime_version, variant),
        )

    def _detect_runtime(
        self,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        This node's (accelerator backend, runtime version, variant), e.g.
        ("cann", "8.2", "910b") — what a version's runtime_images is keyed
        by. A worker with no accelerator reports the "cpu" backend, the
        token the rest of the platform matches such a node under, so it
        reads one entry of the matrix like every other node.

        The variant is the SoC generation for a family that builds one image
        per generation, read the way the inference path reads it — including
        its fallback for an Ascend SoC no variant matches, so the two paths
        do not disagree about what an unknown one runs.
        """
        backend = detect_backend()
        if not (isinstance(backend, str) and backend):
            return CPU_BACKEND, None, None
        version = None
        variant = None
        try:
            devices = detect_devices()
            version = next(
                (
                    device.runtime_version
                    for device in devices
                    if device.runtime_version
                ),
                None,
            )
            if backend == "cann":
                # Filtered on the resolved generation rather than on the SoC
                # string: a device whose SoC matches no generation answers
                # nothing, and stopping there would leave the node without one
                # while another device on it names the answer.
                resolved = (
                    get_ascend_cann_variant((device.appendix or {}).get("arch_family"))
                    for device in devices
                )
                variant = next((name for name in resolved if name), None)
        except Exception as e:
            logger.warning(f"Failed to detect accelerator runtime version: {e}")
        if backend == "cann" and not variant:
            # A failed probe is not a node without a generation. Leaving it
            # unresolved reads as one whose family has no per-generation build,
            # and a version keyed per generation then has nothing for it —
            # reported as an unsupported accelerator, which it is not.
            variant = ASCEND_DEFAULT_VARIANT
        return backend, version, variant

    @staticmethod
    def _host_ipc_enabled(cache_service: CacheServicePublic, component_spec) -> bool:
        """Whether the instance shares the host IPC namespace with the
        engine containers, which is what lets a cache server import their
        KV buffers by CUDA IPC handle (the zero-copy transfer path).

        It follows the component's GPU access: importing an IPC handle
        needs a CUDA context on the same device, so a component that
        mounts no GPU can make no use of the namespace, and asking for it
        anyway costs a privilege some clusters refuse outright
        (Kubernetes PodSecurity baseline rejects hostIPC pods). The
        escape hatch stays either way — the service's env, then the
        worker-global GPUSTACK_HOST_IPC, overrides the default, since the
        CPU host-copy path works without it."""
        service_env = (cache_service.config.env if cache_service.config else None) or {}
        if envs.HOST_IPC_ENV in service_env:
            return to_bool(service_env[envs.HOST_IPC_ENV])
        if envs.HOST_IPC is not None:
            return to_bool(envs.HOST_IPC)
        return component_spec.gpu_access if component_spec is not None else True

    @staticmethod
    def _build_launch_argv(
        cache_service: CacheServicePublic,
        version_config,
        component_spec,
        component: str,
        params: Dict[str, Any],
    ) -> Tuple[Optional[List[str]], bool]:
        """The instance's rendered argument vector and whether it takes
        the image's ENTRYPOINT slot. A declared run command is the whole
        vector and replaces the entrypoint; run_args instead rides as the
        CMD arguments appended to the image's own. A declared component
        owns its launch (one version template cannot serve two roles);
        the version launch serves single-component providers. The user
        parameters filed under this component join its vector — flags
        belong to the binary a role runs, and another's parser would
        reject them (service-level env, by contrast, reaches every
        component: env is namespaced by the consumer)."""
        if component_spec is not None:
            overrides_entrypoint = bool(component_spec.run_command)
            launch_template = component_spec.run_command or component_spec.run_args
        else:
            overrides_entrypoint = bool(version_config.run_command)
            launch_template = version_config.run_command or version_config.run_args
        argv: Optional[List[str]] = None
        if launch_template:
            # Render per token so an optional placeholder resolving to
            # None yields an empty token that is dropped together with
            # the flag it belongs to.
            rendered_tokens = [
                render_argument(token, params) for token in shlex.split(launch_template)
            ]
            argv = drop_empty_flag_values(rendered_tokens)
        parameters = (
            cache_service.config.parameters if cache_service.config else None
        ) or {}
        user_parameters = parameters.get(component)
        if user_parameters:
            argv = (
                merge_flag_arguments(argv, user_parameters)
                if argv
                else list(user_parameters)
            )
        return argv, overrides_entrypoint

    @staticmethod
    def _prepare_data_dirs(component_spec, params: Dict[str, Any]) -> None:
        """Create the directories the component declares it keeps data in,
        before its container starts.

        A server told to keep data somewhere expects the directory to
        exist and dies otherwise. The worker creates it on its own
        filesystem, which is the cache container's too: a worker is
        itself containerized and the runtime mirrors its mounts into the
        workloads it creates — so a path the worker can write is a path
        the cache server will find, and one the worker cannot reach would
        not have been a host path for the cache server either.

        A path whose placeholders have no value is skipped: the
        configuration that would use it is off.
        """
        if component_spec is None:
            return
        seen: List[str] = []
        for template in component_spec.data_dirs:
            path = render_argument(template, params)
            if not path or path in seen:
                continue
            seen.append(path)
            try:
                os.makedirs(path, exist_ok=True)
            except OSError as e:
                raise ValueError(f"Failed to create data directory '{path}': {e}")

    @staticmethod
    def _build_env(
        cache_service: CacheServicePublic,
        version_config,
        component_spec,
        params: Dict[str, Any],
        l2_env: Dict[str, str],
    ) -> Dict[str, str]:
        """Provider env templates render first (the component's over the
        version's); entries rendering empty are dropped so unset optional
        parameters don't produce invalid config. Service-level env
        overrides provider defaults, and the L2 storage credentials
        override both."""
        env: Dict[str, str] = {}
        component_env = component_spec.env if component_spec else {}
        for key, value in {
            **(version_config.env or {}),
            **component_env,
        }.items():
            rendered = render_argument(value, params)
            if rendered:
                env[key] = rendered
        if cache_service.config and cache_service.config.env:
            env.update(cache_service.config.env)
        env.update(l2_env)
        return env

    @staticmethod
    def _build_template_params(
        cache_service: CacheServicePublic,
        provider: CacheProvider,
        port: Optional[int],
        metrics_port: Optional[int],
    ) -> Dict[str, Any]:
        """
        Build the placeholder namespace the version templates render
        against: the reserved platform keys, extended by the provider's
        declared fields carrying configured values (falling back to
        declared defaults). The platform keys win over a same-named field.
        """
        params: Dict[str, Any] = {
            "host": "0.0.0.0",
            "port": port,
            "metrics_port": metrics_port,
            "service_id": cache_service.id,
        }
        field_values = (
            cache_service.config.fields if cache_service.config else None
        ) or {}
        for name, value in resolved_field_values(provider.fields, field_values).items():
            if isinstance(value, bool):
                value = str(value).lower()
            params.setdefault(name, value)
        return params

    def _apply_l2_storage(
        self,
        cache_service: CacheServicePublic,
        provider: CacheProvider,
        component_spec: Optional[CacheProviderComponent],
        argv: Optional[List[str]],
    ) -> Tuple[Optional[List[str]], Dict[str, str]]:
        """
        Attach the service's L2 storage config to the cache server argument
        vector: each entry renders as one occurrence of the provider-declared
        flag carrying its adapter JSON, appended in declared order — the cache
        server prefers the earliest tier for reads and writes to all of them.
        A version running the image's own entrypoint has no vector of its
        own; the flags become its arguments.
        The tiers are a property of the cache rather than of a role, so
        they need no component of their own to be filed under: they go to
        the component engines attach to, the one holding the cache, whose
        binary is the only one that takes the flag.
        Secret-bearing fields go to the returned env; because env vars are
        process-global, two entries delivering a value through the same env
        var cannot coexist. Hand-written occurrences of the flag in the
        user parameters stay usable as an escape hatch for adapter types
        the declaration doesn't cover: they re-append after the structured
        entries, so the UI-visible order keeps the higher read priority.
        Raises ValueError when the provider can't serve the config.
        """
        if component_spec is not None and not component_spec.attach_endpoint:
            return argv, {}
        l2_storages = cache_service.config.l2_storages if cache_service.config else None
        if not l2_storages:
            return argv, {}

        l2_args: List[str] = []
        l2_env: Dict[str, str] = {}
        env_sources: Dict[str, str] = {}
        for l2_storage in l2_storages:
            entry_args, entry_env = render_l2_adapter(
                provider,
                l2_storage.backend,
                l2_storage.params or {},
                l2_storage.adapter_flag_enabled,
            )
            for env_name, value in entry_env.items():
                if env_name in env_sources:
                    raise ValueError(
                        f"L2 storage entries '{env_sources[env_name]}' and "
                        f"'{l2_storage.backend}' both deliver the env var "
                        f"'{env_name}'; only one entry may set it"
                    )
                env_sources[env_name] = l2_storage.backend
                l2_env[env_name] = value
            l2_args.extend(entry_args)

        remaining, hand_written = extract_flag_arguments(
            argv or [], provider.l2_adapter_flag
        )
        if hand_written:
            logger.info(
                f"Cache service {cache_service.name}"
                f"(id={cache_service.id}) also passes "
                f"{provider.l2_adapter_flag} via parameters; appending those "
                f"adapters after the structured entries"
            )
        return remaining + l2_args + hand_written, l2_env

    def _allocate_ports(
        self, instance: CacheServiceInstance, names: List[str]
    ) -> Dict[str, int]:
        """
        Allocate one port on this worker per name the instance's component
        declares.

        Model and cache reservations on this worker are unavailable even
        before their workloads listen. Each port picked excludes the ones
        picked before it, while the shared lock protects the entire allocation.
        """
        names = list(names)
        with self._port_reservations.allocation(
            self._clientset, self._worker_id, cache_instance_id=instance.id
        ) as unavailable_ports:

            def take() -> int:
                port = network.get_free_band(
                    port_range=self._config.service_port_range,
                    unavailable_ports=unavailable_ports,
                )
                unavailable_ports.add(port)
                return port

            # Each port the instance already holds is kept where it still
            # can be: engines attached to this cache server carry them in
            # denormalized snapshots that nothing refreshes, and peers
            # dial what it published, so a port that moves strands both
            # until they are recreated. A name that gains a port — a
            # configuration turning one on — takes a fresh one and leaves
            # the rest alone.
            recorded = instance.ports or {}
            kept: Dict[str, int] = {}
            for name in names:
                port = recorded.get(name)
                if (
                    port
                    and port not in unavailable_ports
                    and network.is_port_available(port)
                ):
                    unavailable_ports.add(port)
                    kept[name] = port
            # Protect all reusable ports before a new declaration can take a
            # lower-numbered port belonging to a later name in the list.
            ports = {name: kept[name] if name in kept else take() for name in names}
            self._assigned_ports[instance.id] = tuple(ports.values())
            return ports

    def _release_ports(self, instance_id: int):
        self._port_reservations.release_cache(instance_id)

    def sync_cache_service_instances_state(self):
        """
        Synchronize managed cache service instances' state on this worker:
        - PENDING past PENDING_START_GRACE_SECONDS -> start (the start path
          is idempotent), recovering starts that never took effect.
        - Workload missing, failed, unhealthy or exited -> restart with
          exponential backoff; after MAX_CONSECUTIVE_RESTARTS crashes -> ERROR.
        - Health probe passes -> RUNNING (healthy).
        - Health probe fails after RUNNING -> UNREACHABLE.
        - STARTING with a failing probe is left alone (still booting).
        """
        # Capture local ownership before reading the watch cache so a newly
        # assigned instance cannot be mistaken for an orphan by this pass.
        with self._start_lock:
            local_instances = dict(self._cache_service_instance_by_instance_id)
            local_ids = (
                set(local_instances)
                | set(self._start_tokens)
                | self._logs.tracked_ids()
            )
        instances_page = self._clientset.cache_service_instances.list(
            params={"worker_id": self._worker_id}
        )
        listed_ids = {instance.id for instance in instances_page.items or []}
        if local_ids - listed_ids:
            # A reconnect can temporarily empty the watch cache. Destructive
            # cleanup requires a complete, authoritative server response.
            instances_page = self._clientset.cache_service_instances.list(
                params={"worker_id": self._worker_id, "page": -1}, use_cache=False
            )
            listed_ids = {instance.id for instance in instances_page.items or []}
            for instance_id in local_ids - listed_ids:
                self._cleanup_unassigned_instance(
                    instance_id, local_instances.get(instance_id)
                )
        # Prune start bookkeeping for rows that no longer exist (a missed
        # DELETED event would otherwise accumulate entries forever).
        with CacheServiceManager._start_lock:
            for stale_id in set(self._last_start_attempt) - listed_ids:
                self._last_start_attempt.pop(stale_id, None)
            for stale_id in local_ids - listed_ids:
                self._last_health_check.pop(stale_id, None)
                self._probe_failures.pop(stale_id, None)
        if not instances_page.items:
            return

        # Parent services are fetched once per sync pass: siblings of a
        # per-node service share the same parent row.
        parent_services: Dict[int, Optional[CacheServicePublic]] = {}
        for instance in instances_page.items:
            if instance.worker_id != self._worker_id:
                continue
            with self._start_lock:
                self._cache_service_instance_by_instance_id[instance.id] = instance
                if instance.id in self._starting:
                    continue
            if instance.state in (
                CacheServiceStateEnum.PENDING,
                CacheServiceStateEnum.STARTING,
            ):
                # A run belongs to the deployment that was healthy. A row
                # entering boot — crash recovery, a manual restart, a fresh
                # placement — starts with a clean slate, so a boot probe can
                # never complete a run left over from the previous process.
                with self._start_lock:
                    self._probe_failures.pop(instance.id, None)
            if instance.state == CacheServiceStateEnum.PENDING:
                self._start_stale_pending_instance(instance)
                continue
            if instance.state not in (
                CacheServiceStateEnum.STARTING,
                CacheServiceStateEnum.RUNNING,
                CacheServiceStateEnum.UNREACHABLE,
            ):
                continue
            try:
                cache_service = self._get_parent_service(
                    parent_services, instance.cache_service_id
                )
                if cache_service is None:
                    # The parent is gone; the instance row is about to be
                    # cascade-deleted, so there is nothing to sync against.
                    logger.debug(
                        f"Skipped syncing cache service instance {instance.id}: "
                        f"parent service {instance.cache_service_id} not found"
                    )
                    continue
                self._sync_single_cache_service_instance_state(instance, cache_service)
            except Exception as e:
                logger.error(
                    f"Failed to sync cache service instance {instance.id} "
                    f"(service id={instance.cache_service_id}) state: {e}"
                )

    def _cleanup_unassigned_instance(
        self, instance_id: int, instance: Optional[CacheServiceInstance]
    ):
        """Apply the deletion path after an authoritative read confirms removal."""
        if instance is not None:
            self._stop_cache_service_instance(instance)
            return
        with self._start_lock:
            token = self._start_tokens.get(instance_id)
            if token is not None:
                token.set()
        if token is None:
            self._logs.remove(instance_id)

    def _start_stale_pending_instance(self, instance: CacheServiceInstance):
        """
        Start a PENDING instance whose start never took effect.

        Starts are triggered by the instance's PENDING event, so a start that
        was lost — event never delivered, worker restarted mid-start, the
        STARTING write-back never reached the server — would otherwise leave
        the instance PENDING forever, with or without a running container.
        Instances PENDING for less than PENDING_START_GRACE_SECONDS are left
        to the event path, starts still in flight are not duplicated, and one
        that already ran that recently is not repeated — a start whose
        write-back never lands would otherwise recreate the container on every
        sync pass.
        """
        now = datetime.now(timezone.utc)
        updated_at = instance.updated_at
        if (
            updated_at is not None
            and (now - updated_at).total_seconds() < PENDING_START_GRACE_SECONDS
        ):
            return

        with CacheServiceManager._start_lock:
            if instance.id in self._starting:
                return
            last_attempt = self._last_start_attempt.get(instance.id)
        if (
            last_attempt is not None
            and (now - last_attempt).total_seconds() < PENDING_START_GRACE_SECONDS
        ):
            return

        logger.info(
            f"Starting cache service instance {instance.id} "
            f"(service id={instance.cache_service_id}): still pending "
            f"after {PENDING_START_GRACE_SECONDS}s"
        )
        self._schedule_start(instance)

    def _get_parent_service(
        self,
        cache: Dict[int, Optional[CacheServicePublic]],
        cache_service_id: int,
    ) -> Optional[CacheServicePublic]:
        if cache_service_id not in cache:
            try:
                cache[cache_service_id] = self._clientset.cache_services.get(
                    id=cache_service_id
                )
            except NotFoundException:
                cache[cache_service_id] = None
        return cache[cache_service_id]

    def _sync_single_cache_service_instance_state(
        self,
        instance: CacheServiceInstance,
        cache_service: CacheServicePublic,
    ):
        """Synchronize a single cache service instance's state."""
        log_path = provision_log_path(self._config.log_dir, instance.id)
        deployment_metadata = instance.get_deployment_metadata()
        workload = get_workload(deployment_metadata.name)

        if not workload or workload.state in [
            WorkloadStatusStateEnum.FAILED,
            WorkloadStatusStateEnum.UNHEALTHY,
            WorkloadStatusStateEnum.INACTIVE,
        ]:
            # An unhealthy container can still hold an idle log stream open.
            # Recovery must reach teardown after a bounded writer stop, as it
            # does for model instances, without waiting for another log line.
            if (
                workload
                and workload.state != WorkloadStatusStateEnum.UNHEALTHY
                and getattr(workload, "loggable", None) != []
                and not self._logs.archive(instance, log_path)
            ):
                return
            self._restart_crashed_cache_service_instance(
                instance, cache_service, deployment_metadata.name
            )
            return

        self._logs.ensure(instance, log_path)

        if workload.state in (
            WorkloadStatusStateEnum.PENDING,
            WorkloadStatusStateEnum.INITIALIZING,
        ):
            message = (
                getattr(workload, "state_message", None)
                or "Waiting for container initialization."
            )
            if message != instance.state_message:
                self._update_cache_service_instance(instance.id, state_message=message)
            return

        now = datetime.now(timezone.utc)
        with self._start_lock:
            last_check = self._last_health_check.get(instance.id)
            if (
                instance.state != CacheServiceStateEnum.STARTING
                and last_check is not None
                and (now - last_check).total_seconds() < 15
            ):
                return
            self._last_health_check[instance.id] = now
        ready = self._probe_ready(
            instance, cache_service.provider_name, cache_service.provider_version
        )
        if ready is None:
            # Nothing was learned about this instance, so nothing is written:
            # the next pass probes again with a catalog it could read.
            logger.debug(
                f"Skipped the health probe of cache service instance "
                f"{instance.name}: the cache provider catalog could not be read"
            )
            return
        now = datetime.now(timezone.utc)
        if ready:
            with self._start_lock:
                self._probe_failures.pop(instance.id, None)
            updates = {}
            if (
                instance.state != CacheServiceStateEnum.RUNNING
                or instance.healthy is not True
            ):
                updates.update(
                    state=CacheServiceStateEnum.RUNNING,
                    healthy=True,
                    last_check_at=now,
                    state_message="",
                )
            # An instance that has stayed healthy past the reset window has
            # broken out of its crash loop; clear the consecutive-restart
            # budget so a much later crash gets a fresh set of attempts.
            if (
                (instance.restart_count or 0) > 0
                and instance.last_restart_time is not None
                and (now - instance.last_restart_time).total_seconds()
                >= RESTART_COUNT_RESET_SECONDS
            ):
                updates["restart_count"] = 0
            if updates:
                self._update_cache_service_instance(instance.id, **updates)
            return

        # An engine that stops consuming requests is dead for its only
        # purpose, so a run of failed request-loop probes restarts it instead
        # of only labelling it. Only a healthy instance starts a run: a
        # STARTING one has never answered, and its probe failures are the
        # boot. Connect and HTTP probes keep the old behaviour — a busy
        # server can miss one short timeout without being wedged.
        if self._probe_restarts_when_unresponsive(cache_service, instance) and (
            instance.state
            in (
                CacheServiceStateEnum.RUNNING,
                # A worker restart empties the in-memory run while the row
                # stays UNREACHABLE; the successor must be able to pick it up.
                CacheServiceStateEnum.UNREACHABLE,
            )
            or instance.id in self._probe_failures
        ):
            with self._start_lock:
                failures = self._probe_failures.get(instance.id, 0) + 1
                self._probe_failures[instance.id] = failures
            if failures >= PROBE_FAILURES_BEFORE_RESTART:
                # A run that ends in a restart is dropped; one that does not
                # (parked, out of attempts, inside the backoff window) stays
                # so a later pass retries, and is pruned with the row.
                if self._restart_crashed_cache_service_instance(
                    instance,
                    cache_service,
                    deployment_metadata.name,
                    failure="stopped answering its health probe",
                ):
                    with self._start_lock:
                        self._probe_failures.pop(instance.id, None)
                return

        if instance.state == CacheServiceStateEnum.RUNNING:
            self._update_cache_service_instance(
                instance.id,
                state=CacheServiceStateEnum.UNREACHABLE,
                healthy=False,
                last_check_at=now,
            )
        # STARTING with a failing probe: the server is still booting, leave it
        # for the next sync round.

    def _restart_crashed_cache_service_instance(
        self,
        instance: CacheServiceInstance,
        cache_service: CacheServicePublic,
        workload_name: str,
        failure: str = "exited",
    ) -> bool:
        """
        Recover a cache service instance whose workload is missing or dead by
        re-entering PENDING (which retriggers the normal start path) with
        exponential backoff. After MAX_CONSECUTIVE_RESTARTS consecutive
        crashes — or immediately when the parent service disables
        restart_on_error — the instance is parked in ERROR until a manual
        restart.

        ``failure`` names what was observed, for the messages: the workload
        is gone by default, and a probe may instead find the server up but
        unresponsive.

        Returns whether a restart was scheduled. False means the instance was
        left where it is: parked in ERROR, still inside its backoff window, or
        out of attempts.
        """
        if cache_service.restart_on_error is False:
            if instance.state != CacheServiceStateEnum.ERROR:
                self._update_cache_service_instance(
                    instance.id,
                    state=CacheServiceStateEnum.ERROR,
                    state_message=(
                        f"Cache server {failure}. Automatic restart is disabled "
                        "for this service; restart it manually."
                    ),
                    healthy=False,
                )
            with self._start_lock:
                self._probe_failures.pop(instance.id, None)
            return False

        restart_count = instance.restart_count or 0
        if restart_count >= MAX_CONSECUTIVE_RESTARTS:
            self._update_cache_service_instance(
                instance.id,
                state=CacheServiceStateEnum.ERROR,
                state_message=(
                    f"Cache server keeps crashing "
                    f"({MAX_CONSECUTIVE_RESTARTS} restarts attempted). "
                    "Check the service logs for the failure cause."
                ),
                healthy=False,
            )
            with self._start_lock:
                self._probe_failures.pop(instance.id, None)
            return False

        now = datetime.now(timezone.utc)
        delay = min(
            RESTART_BACKOFF_BASE_SECONDS * 2**restart_count,
            RESTART_BACKOFF_MAX_SECONDS,
        )
        last_restart_time = instance.last_restart_time
        if (
            last_restart_time is not None
            and (now - last_restart_time).total_seconds() < delay
        ):
            # Within the backoff window; retry on a later sync round.
            return False

        self._logs.stop(instance.id)
        try:
            delete_workload(workload_name)
        except Exception as e:
            # The workload may already be gone.
            logger.debug(
                f"Skipped deleting crashed cache service workload "
                f"{workload_name}: {e}"
            )

        attempt = restart_count + 1
        logger.info(
            f"Restarting cache service {cache_service.name} instance "
            f"(id={instance.id}) whose server {failure}, "
            f"attempt {attempt}/{MAX_CONSECUTIVE_RESTARTS}"
        )
        self._update_cache_service_instance(
            instance.id,
            state=CacheServiceStateEnum.PENDING,
            restart_count=attempt,
            last_restart_time=now,
            state_message=(
                f"Cache server {failure}; restarting "
                f"(attempt {attempt}/{MAX_CONSECUTIVE_RESTARTS})."
            ),
            healthy=False,
        )
        # The replacement boots clean: its probe failures must not finish a
        # run that belonged to the deployment being retired.
        with self._start_lock:
            self._probe_failures.pop(instance.id, None)
        return True

    def _probe_restarts_when_unresponsive(
        self, cache_service: CacheServicePublic, instance: CacheServiceInstance
    ) -> bool:
        """Whether a failed probe of this instance warrants a restart.

        Only the request-loop probe can tell a wedged engine from a busy one,
        so only its providers opt in; the others keep the historical
        "unreachable, wait" behaviour on a failed probe.
        """
        provider, _ = self._provider_catalog.lookup(cache_service.provider_name)
        return (
            provider is not None
            and provider.health_check_for(instance.component).scheme == "zmq"
        )

    def _probe_ready(
        self,
        instance: CacheServiceInstance,
        provider_name: str,
        provider_version: Optional[str] = None,
    ) -> Optional[bool]:
        """
        Probe the cache server per the provider's health check declaration.
        Managed cache servers run with host networking on this worker, so
        loopback reaches them directly.

        ``None`` means the probe could not be made rather than that it failed:
        the declaration says which port to reach and how, and without a catalog
        to read it from, a component binding anything but the default port
        would be called unreachable for want of a declaration this worker could
        not fetch.
        """
        provider, catalog_read = self._provider_catalog.lookup(provider_name)
        if provider is None and not catalog_read:
            return None
        # A declared component may probe differently from the provider
        # default (e.g. a master's HTTP metrics endpoint vs a store's
        # plain TCP port).
        health_check = (
            provider.health_check_for(instance.component)
            if provider
            else CacheProviderHealthCheck()
        )
        host = "127.0.0.1"
        target = (
            provider.probe_port_name(instance.component)
            if provider
            else DEFAULT_PORT_NAME
        )
        port = (instance.ports or {}).get(target)
        if not port:
            return False

        if health_check.scheme == "zmq":
            requests = _mp_ping_requests(provider_version)
            # An unversioned image may speak any of the frozen ids; the
            # likeliest one (newest line) gets the full budget so a busy but
            # healthy server is not rushed, and the fallbacks share a floor.
            fallback_timeout = max(
                HEALTH_PROBE_TIMEOUT_SECONDS / len(requests),
                MIN_MP_PING_ATTEMPT_TIMEOUT_SECONDS,
            )
            for index, (operation_id, payloads) in enumerate(requests):
                timeout = (
                    HEALTH_PROBE_TIMEOUT_SECONDS if index == 0 else fallback_timeout
                )
                if _probe_mp_ping(host, port, operation_id, payloads, timeout):
                    return True
            return False

        if health_check.scheme == "http":
            path = health_check.path or "/"
            if not path.startswith("/"):
                path = "/" + path
            try:
                resp = httpx.get(
                    f"http://{host}:{port}{path}",
                    timeout=HEALTH_PROBE_TIMEOUT_SECONDS,
                )
                return resp.status_code < 400
            except Exception:
                return False

        try:
            with socket.create_connection(
                (host, port), timeout=HEALTH_PROBE_TIMEOUT_SECONDS
            ):
                return True
        except Exception:
            return False

    def _stop_cache_service_instance(self, instance: CacheServiceInstance):
        """
        Stop the instance's workload and free its tracked ports.

        Args:
            instance: The cache service instance to stop.
        """
        with self._start_lock:
            token = self._start_tokens.get(instance.id)
            if token is not None:
                token.set()
            # Retain the binding until teardown succeeds so the state sync can
            # retry a failed runtime call without waiting for the orphan cleaner.
            self._cache_service_instance_by_instance_id[instance.id] = instance
        deployment_metadata = instance.get_deployment_metadata()
        try:
            delete_workload(deployment_metadata.name)
        except Exception as e:
            # The workload may already be gone (never created or cleaned up).
            logger.warning(
                f"Failed to delete cache service workload "
                f"{deployment_metadata.name}: {e}"
            )
            return
        with self._start_lock:
            # A queued start can claim its token while the runtime call blocks.
            # Its finalizer must repeat teardown and retain ownership of its logs.
            token = self._start_tokens.get(instance.id)
            if token is not None:
                token.set()
                # Provisioning can still create a workload after this delete.
                # Its finalizer owns the reservation until cleanup completes.
                return
            self._cache_service_instance_by_instance_id.pop(instance.id, None)
        self._release_ports(instance.id)
        self._forget_start(instance.id)
        if token is None:
            self._logs.remove(instance.id)
        logger.info(
            f"Stopped cache service instance {instance.id} "
            f"(service id={instance.cache_service_id})"
        )

    def _update_cache_service_instance(self, id: int, **kwargs) -> bool:
        """
        Update cache service instance with given fields.

        Args:
            id: The ID of the cache service instance to update.
            **kwargs: The fields to update, group by field name and value.

        Returns:
            Whether the update was applied. A failed write-back is reported
            rather than raised: callers run on the watch event loop or the
            sync thread, where an exception would be dropped, and the sync
            pass re-drives what the lost update would have set.
        """
        try:
            current = self._clientset.cache_service_instances.get(id=id)
            instance = CacheServiceInstanceUpdate.model_validate(
                {**current.model_dump(), **kwargs}
            )

            self._clientset.cache_service_instances.update(id=id, model_update=instance)
            return True
        except NotFoundException:
            logger.warning(
                f"Cache service instance with ID {id} not found when trying "
                "to update."
            )
            return False
        except Exception as e:
            logger.error(f"Failed to update cache service instance {id}: {e}")
            return False
