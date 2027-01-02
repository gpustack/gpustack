import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerProfileEnum,
    WorkloadPlan,
    create_workload,
    ContainerMount,
    ContainerMountModeEnum,
    ContainerPort,
    ContainerRestartPolicyEnum,
    ContainerFile,
)
from gpustack.logging import log_export_configured
from gpustack.observability.tracing import (
    allows_managed_engine_tracing,
    set_engine_trace_instance,
    set_engine_trace_service_name,
)
from gpustack.policies.omni_profiles import (
    resolve_omni_platform,
    should_skip_auto_omni_tp,
)
from gpustack.schemas.models import (
    BackendEnum,
    ModelInstance,
    PDModeEnum,
    SpeculativeConfig,
    ModelInstanceDeploymentMetadata,
    get_backend,
    get_engine_version,
    is_omni_model,
    DPRankPlacement,
    ModelInstanceWorkload,
    ModelInstanceComponent,
    ModelInstanceWorkloadStateEnum,
    RoleNameEnum,
    find_role,
    require_backend_family,
)
from gpustack.schemas.pd_mode_resolution import VLLM_KV_EVENT_WRAPPER
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.utils import network
from gpustack.utils.command import (
    ExecutorBackend,
    backend_version_in_range,
    extract_flag_arguments,
    find_parameter,
    flatten_to_argv,
    find_last_parameter,
    find_bool_parameter,
    extend_args_no_exist,
    engine_version_schedules_by_priority,
    extend_vllm_priority_scheduling_arguments,
    is_parameter_key,
    request_priority_injection_enabled,
    resolve_executor_backend,
)
from gpustack.utils.envs import sanitize_env
from gpustack.utils.hybrid_attention import is_hybrid_attention
from gpustack.utils.unit import byte_to_gib
from gpustack.validation.scheduler import EngineValidation
from gpustack.utils.vllm_kv_cache import (
    supports_vllm_pipeline_offload,
    is_vllm_local_kv_cache_vendor_supported,
    is_vllm_prefix_caching_disabled,
    uses_ascend_offloading_connector,
    uses_vllm_native_cpu_offload,
    vllm_local_kv_cache_unsupported_reason,
)
from gpustack.worker.speculative import (
    compose_speculative_config,
    without_speculative_config,
)
from gpustack.utils.ascend_sleep import (
    ascend_sleep_environment,
    wants_expandable_segments,
    with_plain_weights,
    without_additional_config,
)
from gpustack.utils.engine_endpoints import loopback_host
from gpustack.utils.engine_sleep import (
    ENABLE_SLEEP_MODE,
    VLLM_SLEEP_DEV_MODE_ENV,
    sleep_enabled,
    sleeps_in_pool,
)
from gpustack.utils.vllm_topology import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    MultinodeShape,
    MultinodeUserParallelism,
    VLLM_HYBRID_LB_ALIASES,
    VLLM_HYBRID_LB_NEGATIVE_ALIASES,
    VLLM_MP_CONNECTING_PORT_COUNT,
    parse_user_parallelism,
    ray_dp_requires_rpc_port,
    validate_multinode_topology,
    external_lb_parallelism,
    managed_lb_parallelism,
    multi_port_external_lb_parallelism,
    validate_multi_port_external_lb_parameters,
    validate_managed_http_parameters,
    validate_pd_lb_command,
    external_lb_fragments,
    vllm_lb_mode,
    manual_dp_enabled,
    normalize_vllm_parameters,
    model_executor_backend,
    vllm_executor_backend,
    vllm_executor_parameter,
)
from gpustack.utils.version import version_in_range
from gpustack.utils.model_config import get_hf_text_config
from gpustack.utils.runtime import set_container_rdma
from gpustack.utils.template import render_values
from gpustack.validation.pd.effective import (
    NIXL_SIDE_CHANNEL_ENV,
    suppressed_environment,
)
from gpustack.worker import fast_load
from gpustack.worker.compile_cache import VLLM_CACHE_SUBDIRECTORY
from gpustack.worker.pd_injection import managed_pd_engine_id
from gpustack.utils.model_instance_workers import get_model_instance_workloads
from gpustack.worker.kv_transfer import (
    TOP_LEVEL_ONLY_KEYS,
    compose_kv_transfer_config,
    descriptor_in,
)
from gpustack.worker.backends.base import (
    InferenceServer,
    is_ascend_310p,
    is_ascend,
    cal_distributed_parallelism_arguments,
    read_lora_max_rank,
)

logger = logging.getLogger(__name__)

# Device types whose vLLM Ray workers ask for the "GPU" resource.
_RAY_GPU_DEVICE_TYPES = ("cuda", "rocm")

# vLLM only accepts a fixed set of values for --max-lora-rank; a rank in between
# must be rounded up to the next allowed value.
_VLLM_LORA_RANK_CHOICES = (8, 16, 32, 64, 128, 256, 320, 512)
_MOONCAKE_BOOTSTRAP_PORT_ENV = "VLLM_MOONCAKE_BOOTSTRAP_PORT"

_VLLM_ENTRYPOINTS = {"vllm", VLLM_KV_EVENT_WRAPPER}
_VLLM_PARALLEL_ALIASES = {
    "--tp": "--tensor-parallel-size",
    "--pp": "--pipeline-parallel-size",
    "--dp": "--data-parallel-size",
    "--dpl": "--data-parallel-size-local",
    "--pcp": "--prefill-context-parallel-size",
}

# Topology readers accept either prefix for short aliases. Consume both before
# rebuilding the managed options with vLLM's canonical long names.
_MANAGED_PARALLEL_SHORT_OPTIONS = {
    f"{prefix}{name}"
    for name in ("dpn", "dpr", "dps", "dp", "dpl", "tp", "pp", "dprl")
    for prefix in ("-", "--")
}
_MANAGED_LB_SHORT_FLAGS = {
    f"{prefix}{name}" for name in ("dpe", "dpm", "dph") for prefix in ("-", "--")
}

_DEVICE_TASK_EXEC = """import json, os, sys
key, count, indexes = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
visible = os.environ.get(key)
if visible is None and key != 'CUDA_VISIBLE_DEVICES':
    raise SystemExit('Missing runtime visible device mask: ' + key)
pool = visible.split(',') if visible is not None else [str(i) for i in range(count)]
if len(pool) != count or any(not item.strip() for item in pool):
    raise SystemExit('Runtime visible device count differs from the assigned device count')
os.environ[key] = ','.join(pool[i].strip() for i in indexes)
if key == 'ASCEND_RT_VISIBLE_DEVICES':
    os.environ['NPU_VISIBLE_DEVICES'] = os.environ[key]
cache_root = os.environ.get('VLLM_CACHE_ROOT')
if cache_root:
    # AOT graphs encode logical device indices, which depend on the local pool size.
    os.environ['VLLM_CACHE_ROOT'] = os.path.join(
        cache_root, 'isolated_devices', str(len(indexes))
    )
os.execvpe(sys.argv[4], sys.argv[4:], os.environ)
"""


def _router_uses_reserved_bootstrap_port(model) -> bool:
    from gpustack.server.pd.mode_catalog import pd_mode_for_model
    from gpustack.utils.pd_router_launch import resolve_router_launch

    if (
        find_role(model, RoleNameEnum.ROUTER) is None
        or resolve_router_launch(model).command
    ):
        return False
    mode = pd_mode_for_model(model)
    peers = mode.router.peers if mode and mode.router else None
    return peers is not None and "{{peer.ports.bootstrap}}" in (
        peers.prefill or {}
    ).get("value", "")


def _top_level_only_keys(
    model, *, backend_family: Optional[str] = None
) -> Tuple[str, ...]:
    """Settings this engine reads only off a top-level connector descriptor.

    Declared in `pd-modes.yaml` under `composed_cache.top_level_only` and read
    here rather than inside the composer, which stays a pure function over
    descriptors. A catalog that cannot be reached is not a reason to fail a
    launch: the composition still happens, just without lifting anything, which
    is the behaviour of every release before the declaration existed.
    """
    family = require_backend_family(get_backend(model), backend_family)
    try:
        from gpustack.server.pd.mode_catalog import get_composed_cache

        declared = get_composed_cache(family)
    except Exception as e:  # noqa: BLE001 - catalog is advisory here
        logger.debug("Could not read the composed-cache declaration: %s", e)
        return TOP_LEVEL_ONLY_KEYS
    return tuple(declared.top_level_only) if declared else TOP_LEVEL_ONLY_KEYS


def _expand_vllm_parallel_aliases(arguments: List[str]) -> List[str]:
    """Expand only double-dash short options, which the vLLM CLI rejects."""
    result = list(arguments)
    for index, token in enumerate(arguments):
        if token == "--":
            break
        key, sep, value = token.partition("=")
        if key in _VLLM_PARALLEL_ALIASES:
            result[index] = f"{_VLLM_PARALLEL_ALIASES[key]}{sep}{value}"
    return result


def _round_up_vllm_lora_rank(rank: int) -> int:
    for choice in _VLLM_LORA_RANK_CHOICES:
        if rank <= choice:
            return choice
    return rank  # Beyond the known set: pass through and let vLLM validate it.


def _uses_vllm_rust_frontend(env: Dict[str, str]) -> bool:
    """Whether ``VLLM_USE_RUST_FRONTEND`` enables vLLM's Rust frontend.

    vLLM parses this variable with ``int()``, so only non-zero integers enable it.
    """
    raw = str(env.get("VLLM_USE_RUST_FRONTEND") or "").strip()
    try:
        return bool(int(raw))
    except ValueError:
        return False


def _rust_frontend_supports_tracing(engine_version: Optional[str]) -> bool:
    """Whether vLLM's Rust frontend can export request traces.

    No vLLM release supports this yet. Upstream support is tracked in
    https://github.com/vllm-project/vllm/issues/44757.
    """
    return False


def _vllm_command_argv(
    entrypoint: Optional[List[str]], arguments: List[str], *, managed: bool
) -> List[str]:
    """A complete serve command replaces the entrypoint only in managed launches."""
    argv = normalize_vllm_parameters(arguments, tokenized=True)
    if (
        managed
        and len(argv) > 1
        and Path(argv[0]).name in _VLLM_ENTRYPOINTS
        and argv[1] == "serve"
    ):
        return argv
    return normalize_vllm_parameters(entrypoint, tokenized=True) + argv


def extend_vllm_mounted_lora_arguments(
    arguments: List[str],
    mounted_loras: Optional[list],
    base_model_name: str,
    backend_parameters: Optional[List[str]],
    *,
    entrypoint: Optional[List[str]] = None,
    managed: bool = False,
    tokenized: bool = False,
) -> None:
    """
    Inject vLLM LoRA flags from model instance mounted_loras.

    An explicit --lora-modules in backend_parameters replaces the mounted
    adapters and their limits, but still needs LoRA enabled.

    vLLM expects adapters via --lora-modules {json} ... where each JSON object
    contains name, path, and base_model_name.
    """
    if not mounted_loras:
        return
    parameters = normalize_vllm_parameters(backend_parameters, tokenized=tokenized)
    if find_parameter(parameters, ["lora-modules"], tokenized=True):
        command = _vllm_command_argv(entrypoint, arguments, managed=managed)
        options = {arg.partition("=")[0] for arg in command + parameters}
        if options.isdisjoint(("--enable-lora", "--disable-lora", "--no-enable-lora")):
            arguments.append("--enable-lora")
        return

    modules = []
    for m in mounted_loras:
        if not m.lora_name or not m.path:
            continue
        modules.append(
            {
                # m.lora_name is the fully-qualified "<base>:<lora>" id; passed
                # through so the engine registers under the same name clients send.
                "name": m.lora_name,
                "path": m.path,
                "base_model_name": base_model_name,
            }
        )
    if not modules:
        return

    extend_args_no_exist(arguments, "--enable-lora")
    extend_args_no_exist(arguments, ("--max-loras", str(len(modules))))
    if not any(
        a == "--lora-modules" or a.startswith("--lora-modules=") for a in arguments
    ):
        arguments.append("--lora-modules")
        for m in modules:
            arguments.append(json.dumps(m))

    if not find_parameter(parameters, ["max-lora-rank"], tokenized=True):
        max_rank = read_lora_max_rank([m["path"] for m in modules])
        if max_rank:
            extend_args_no_exist(
                arguments,
                ("--max-lora-rank", str(_round_up_vllm_lora_rank(max_rank))),
            )


@dataclass
class _VLLMArgsContext:
    """
    Derived inputs shared by every `_build_*_arguments` step.

    Computed once per `_build_command_args` invocation so individual builders
    stay side-effect-free and don't re-evaluate the same predicates.
    """

    port: int
    is_distributed: bool
    executor_backend: ExecutorBackend
    topology: Optional["MultinodeTopology"]
    is_omni: bool
    entrypoint: Optional[List[str]]
    deployment_metadata: Optional[ModelInstanceDeploymentMetadata]
    generated_arguments: Optional[List[str]] = None
    user_arguments: Optional[List[str]] = None
    parallelism_arguments: Optional[List[str]] = None
    uses_default_command: bool = True


class VLLMServer(InferenceServer):
    """
    Containerized vLLM inference server backend using gpustack-runtime.

    This backend runs vLLM in a Docker container managed by gpustack-runtime,
    providing better isolation, resource management, and deployment consistency.
    """

    def start(self):  # noqa: C901
        try:
            self._start()
        except Exception as e:
            self._handle_error(e)

    def _start(self):
        logger.info(f"Starting vLLM model instance: {self._model_instance.name}")

        # Prepare distributed information.
        deployment_metadata = self._get_deployment_metadata()

        # Resolve image first so that Auto-selected backend_version is populated
        # before building env and command args (both depend on it).
        image = self._get_configured_image()
        if not image:
            raise ValueError("Failed to get vLLM backend image")

        command = self._get_configured_entrypoint(["vllm", "serve"])
        ctx = self._make_args_context(
            port=self._get_serving_port(),
            is_distributed=(
                deployment_metadata.distributed
                and get_model_instance_workloads(self._model_instance) is None
            ),
            entrypoint=command,
            deployment_metadata=deployment_metadata,
        )
        env = self._get_configured_env(
            is_distributed=deployment_metadata.distributed,
            deployment_metadata=deployment_metadata,
            topology=ctx.topology,
            executor_backend=ctx.executor_backend,
        )
        command_args, injected = self._build_command_args(
            ctx.port, ctx.is_distributed, ctx=ctx, env=env
        )
        if not self._native_sleep_enabled:
            env[VLLM_SLEEP_DEV_MODE_ENV] = "0"
        self._set_epd_nixl_conv_state_layout(env, command_args)
        command_script = self._get_serving_command_script(env)

        recorded = self._record_injected_parameters(injected, env)
        if self._native_sleep_enabled and not recorded:
            raise RuntimeError(
                "Cannot publish the vLLM Sleep engine's isolated address"
            )

        self._create_workload(
            deployment_metadata=deployment_metadata,
            command=command,
            command_script=command_script,
            command_args=command_args,
            env=env,
            image=image,
            executor_backend=ctx.executor_backend,
        )

    def _create_workload(
        self,
        deployment_metadata: ModelInstanceDeploymentMetadata,
        command: Optional[List[str]],
        command_script: Optional[str],
        command_args: List[str],
        env: Dict[str, str],
        image: str,
        *,
        executor_backend: Optional[ExecutorBackend] = None,
    ):
        managed = get_model_instance_workloads(self._model_instance) is not None
        original_command, original_args = command, command_args
        command, command_args = self._override_entrypoint(
            command, command_args, command_script
        )

        resources = self._get_configured_resources()

        mounts = self._get_configured_mounts()

        ports = self._get_configured_ports()

        # Read container config from environment variables
        container_config = self._get_container_env_config(env)

        run_container = Container(
            image=image,
            name="default",
            profile=ContainerProfileEnum.RUN,
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            execution=ContainerExecution(
                privileged=True,
                command=command,
                command_script=command_script,
                args=command_args,
                run_as_user=container_config.user,
                run_as_group=container_config.group,
            ),
            envs=[
                ContainerEnv(
                    name=name,
                    value=value,
                )
                for name, value in env.items()
            ],
            resources=resources,
            mounts=mounts,
            files=self._get_configured_files(),
            ports=ports,
        )
        if self._should_enable_rdma(resources):
            set_container_rdma(run_container)

        executor_backend = (
            "mp" if managed else executor_backend or self._executor_backend()
        )

        # Adjust run container for distributed follower (Ray path only).
        # For MP multi-node followers, --headless and topology args injected
        # by _build_command_args, so no command swap is needed.
        if deployment_metadata.distributed_follower and executor_backend == "ray":
            ray_command, ray_command_args, ray_ports = self._build_ray_configuration(
                is_leader=False,
            )
            ray_command, ray_command_args = self._override_entrypoint(
                ray_command,
                ray_command_args,
                command_script,
            )

            run_container.execution.command = ray_command
            # run_container.execution.command_script = command_script # already set
            run_container.execution.args = ray_command_args
            run_container.ports = ray_ports

        # Create sidecar container for distributed leader (Ray path only).
        # Headless leader runs vLLM directly with DP coordination args; no
        # ray-head sidecar is required.
        sidecar_container = None
        if deployment_metadata.distributed_leader and executor_backend == "ray":
            existing_tmp = next(
                (m for m in run_container.mounts if m.path.rstrip("/") == "/tmp"),
                None,
            )
            if existing_tmp is None:
                run_container.mounts.append(
                    ContainerMount(
                        path="/tmp",
                        volume="tmp-volume",
                    ),
                )
            elif existing_tmp.mode == ContainerMountModeEnum.ROX:
                raise ValueError(
                    "Distributed Ray vLLM deployments require a writable '/tmp' mount."
                )

            ray_command, ray_command_args, ray_ports = self._build_ray_configuration(
                is_leader=True,
            )
            ray_command, ray_command_args = self._override_entrypoint(
                ray_command,
                ray_command_args,
                command_script,
            )

            # Copy envs and override RAY_LOG_TO_STDERR for the sidecar
            # so Ray head logs go to stderr (captured by container log stream),
            # while keeping RAY_LOG_TO_STDERR=0 in the main container to avoid
            # polluting vLLM's log output with Ray worker logs.
            sidecar_envs = list(run_container.envs)
            ray_stderr_found = False
            for i, e in enumerate(sidecar_envs):
                if e.name == "RAY_LOG_TO_STDERR":
                    sidecar_envs[i] = ContainerEnv(name="RAY_LOG_TO_STDERR", value="1")
                    ray_stderr_found = True
                    break
            if not ray_stderr_found:
                sidecar_envs.append(ContainerEnv(name="RAY_LOG_TO_STDERR", value="1"))

            sidecar_container = Container(
                image=image,
                name="ray-head",
                profile=ContainerProfileEnum.RUN,
                restart_policy=ContainerRestartPolicyEnum.NEVER,
                execution=ContainerExecution(
                    privileged=True,
                    command=ray_command,
                    command_script=command_script,
                    args=ray_command_args,
                    run_as_user=container_config.user,
                    run_as_group=container_config.group,
                ),
                envs=sidecar_envs,
                resources=run_container.resources,
                mounts=run_container.mounts,
                files=run_container.files,
                ports=ray_ports,
            )

        host_ipc = self._host_ipc_enabled()
        shm_size = self._resolve_shm_size(
            container_config, resources, host_ipc=host_ipc
        )

        logger.info(
            "%s vLLM workload: %s",
            "Preparing" if managed else "Creating",
            deployment_metadata.name,
        )
        logger.info(
            f"With image: {image}, "
            f"command: [{' '.join(command) if command else ''}], "
            f"arguments: [{' '.join(command_args) if command_args else ''}], "
            f"ports: [{','.join([str(port.internal) for port in ports])}], "
            f"shm_size: {self._format_shm_size_for_log(shm_size, host_ipc)}, "
            f"host_ipc: {host_ipc}, "
            f"envs(inconsistent input items mean unchangeable):{os.linesep}"
            f"{os.linesep.join(f'{k}={v}' for k, v in sorted(sanitize_env(env).items()))}"
        )

        # The ray-head sidecar keeps the raylet outside the driver
        # container's PID namespace, and ray >= 2.55
        # (ray-project/ray#61029) resolves the driver's node by scanning
        # locally visible raylet processes. Always request the shared PID
        # namespace when the sidecar exists: the runtime prefers a resolved
        # host_pid (explicit, or the Ascend A5 derivation) over this field,
        # so A5 keeps the host namespace its CPU binding needs, while every
        # other backend joins the pause container's shared namespace and
        # the driver's scan sees the sidecar's raylet.
        pid_shared = bool(sidecar_container)

        workload_plan = WorkloadPlan(
            name=deployment_metadata.name,
            host_network=True,
            pid_shared=pid_shared,
            # Host IPC only when a shared cache service is attached: its
            # CUDA-IPC transfer path imports the engine's KV buffers by IPC
            # handle. Everything else keeps the private /dev/shm sized by
            # shm_size.
            host_ipc=host_ipc,
            shm_size=shm_size,
            containers=(
                [run_container]
                if not sidecar_container
                else [run_container, sidecar_container]
            ),
            run_as_user=container_config.user,
            run_as_group=container_config.group,
        )
        if managed:
            configure = {
                "multi_port_external": self._configure_multi_port_external_workload,
                "hybrid": self._configure_hybrid_workload,
                "external": self._configure_external_workload,
            }[vllm_lb_mode(self._model.backend_parameters)]
            manifest = configure(workload_plan, original_command, original_args)
            transformed = self._transform_workload_plan(workload_plan)
            self._record_workload_env(workload_plan)
            self._workload_plan_callback([manifest], [transformed])
        else:
            transformed = self._transform_workload_plan(workload_plan)
            self._record_workload_env(workload_plan)
            create_workload(transformed)

        logger.info(
            "%s vLLM workload: %s",
            "Prepared" if managed else "Created",
            deployment_metadata.name,
        )

    def _configure_multi_port_external_workload(
        self, plan: WorkloadPlan, command: Optional[List[str]], arguments: List[str]
    ) -> ModelInstanceWorkload:
        """Register multi-port External-LB child APIs while retaining its single launcher."""
        mi = self._model_instance
        if mi.role:
            from gpustack.validation.pd.roles import validate_external_pd_membership

            validate_external_pd_membership(
                str(self._model.disaggregation.mode),
                BackendEnum.VLLM,
                self._model.backend_parameters,
            )
        parameters = normalize_vllm_parameters(
            list(command or []) + arguments, tokenized=True
        )
        validate_multi_port_external_lb_parameters(parameters, tokenized=True)
        config = get_hf_text_config(self._get_pretrained_config())
        if not any(
            getattr(config, key, 0)
            for key in (
                "n_routed_experts",
                "num_local_experts",
                "num_experts",
                "moe_num_experts",
            )
        ):
            raise ValueError(
                "Multi-port External-LB requires a verified MoE model configuration."
            )
        devices = self._get_selected_gpu_devices()
        if (
            not devices
            or devices[0].type not in ("cuda", "cann")
            or any(device.type != devices[0].type for device in devices)
        ):
            raise ValueError(
                "Multi-port External-LB requires homogeneous CUDA or Ascend devices."
            )
        if mi.role and devices[0].type != "cuda":
            raise ValueError("Multi-port External-LB PD supports only CUDA NIXL.")
        members = [mi] + list(mi.distributed_servers.subordinate_workers or [])
        index = [member.worker_id for member in members].index(self._worker.id)
        counts = [
            len(devices) if i == index else len(w.gpu_indexes or [])
            for i, w in enumerate(members)
        ]
        topology = multi_port_external_lb_parallelism(
            self._model.backend_parameters, counts
        )
        if (
            multi_port_external_lb_parallelism(parameters, counts, tokenized=True)
            != topology
        ):
            raise ValueError(
                "Multi-port External-LB command must match the allocated parallelism."
            )
        fragments = external_lb_fragments(counts, topology, index)
        start = find_last_parameter(
            parameters, ["data-parallel-start-rank", "dpr", "dps"], tokenized=True
        )
        if start is not None and int(start) != fragments[0].dp_rank:
            raise ValueError(
                "Multi-port External-LB start rank must match the allocated Worker ranks."
            )
        bands = mi.named_ports or {}
        api = bands.get("_vllm_external_api")
        rpc = bands.get("_vllm_external_rpc")
        supervisor = bands.get("_vllm_multi_port_external_supervisor")
        master = bands.get("_vllm_mp_connecting")
        if (
            not api
            or api.count != topology.dp
            or not rpc
            or not supervisor
            or not master
        ):
            raise ValueError(
                "Multi-port External-LB API, RPC and supervisor ports must be allocated first."
            )
        requested = find_last_parameter(
            parameters, ["data-parallel-supervisor-port"], tokenized=True
        )
        if requested is not None and int(requested) != supervisor.base:
            raise ValueError(
                "Multi-port External-LB command must use the reserved supervisor port."
            )
        if api.base <= supervisor.base < api.base + api.count:
            raise ValueError(
                "Multi-port External-LB supervisor port overlaps rank APIs."
            )
        base = self._external_command(command, arguments)
        base += [
            "--data-parallel-multi-port-external-lb",
            "--data-parallel-size",
            str(topology.dp),
            "--data-parallel-size-local",
            str(len(fragments)),
            "--data-parallel-start-rank",
            str(fragments[0].dp_rank),
            "--tensor-parallel-size",
            str(topology.tp),
            "--pipeline-parallel-size",
            str(topology.pp),
            "--data-parallel-address",
            mi.worker_ip or self._worker.ip,
            "--data-parallel-rpc-port",
            str(rpc.base),
            "--data-parallel-supervisor-port",
            str(supervisor.base),
            "--api-server-count",
            "1",
            "--host",
            self._worker.ip,
            "--port",
            str(api.base + fragments[0].dp_rank),
        ]
        container = plan.containers[0]
        if mi.role in ("prefill", "decode"):
            base, pd_env = self._managed_pd_endpoint(
                base, api.base + fragments[0].dp_rank, container
            )
            env = {item.name: item.value for item in container.envs or []}
            env.update(pd_env)
            container.envs = [
                ContainerEnv(name=name, value=value) for name, value in env.items()
            ]
        container.envs = [
            item
            for item in container.envs or []
            if item.name
            not in ("VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT", "VLLM_PORT")
        ] + [
            ContainerEnv(
                name="VLLM_DP_MASTER_IP", value=mi.worker_ip or self._worker.ip
            ),
            ContainerEnv(name="VLLM_DP_MASTER_PORT", value=str(master.base)),
        ]
        container.execution.command, container.execution.args = (
            self._override_entrypoint(base, [], container.execution.command_script)
        )
        self._configure_shutdown_budget(plan, [{'argv': base}])
        return ModelInstanceWorkload(
            name=plan.name,
            worker_id=self._worker.id,
            state=ModelInstanceWorkloadStateEnum.PENDING,
            dp_rank_placements=[
                DPRankPlacement(
                    dp_rank=f.dp_rank,
                    node_rank=0,
                    gpu_indexes=[devices[position].index for position in f.positions],
                    api_port=api.base + f.dp_rank,
                    ready=False,
                )
                for f in fragments
            ],
        )

    def _configure_hybrid_workload(
        self, plan: WorkloadPlan, command: Optional[List[str]], arguments: List[str]
    ) -> ModelInstanceWorkload:
        """Run one native shared API, or supervise all allocated compute fragments."""
        mi = self._model_instance
        parameters = normalize_vllm_parameters(
            list(command or []) + arguments, tokenized=True
        )
        validate_managed_http_parameters(parameters, tokenized=True)
        if vllm_lb_mode(parameters, tokenized=True) not in ("internal", "hybrid"):
            raise ValueError("The command must preserve the selected Hybrid-LB mode.")
        devices = self._get_selected_gpu_devices()
        members = [mi] + list(mi.distributed_servers.subordinate_workers or [])
        index = [member.worker_id for member in members].index(self._worker.id)
        counts = [
            len(devices) if i == index else len(w.gpu_indexes or [])
            for i, w in enumerate(members)
        ]
        topology = managed_lb_parallelism(self._model.backend_parameters, counts)
        if vllm_lb_mode(self._model.backend_parameters) != "hybrid":
            raise ValueError("Hybrid components require a Hybrid-LB model.")
        fragments = external_lb_fragments(counts, topology, index)
        api = (mi.named_ports or {}).get("_vllm_external_api")
        rpc = (mi.named_ports or {}).get("_vllm_external_rpc")
        if not api or api.count != 1 or not rpc or rpc.count != 1:
            raise ValueError("Hybrid API and RPC ports must be allocated first.")
        if (
            not devices
            or devices[0].type not in ("cuda", "cann")
            or any(d.type != devices[0].type for d in devices)
        ):
            raise ValueError("Hybrid-LB requires homogeneous CUDA or Ascend devices.")
        container = plan.containers[0]
        owns_api = fragments[0].node_rank == 0
        base = self._external_command(
            command, arguments, keep_api_server_count=owns_api
        )
        if mi.role in ("prefill", "decode"):
            base, pd_env = self._managed_pd_endpoint(base, api.base, container)
            env = {item.name: item.value for item in container.envs or []}
            env.update(pd_env)
            container.envs = [
                ContainerEnv(name=name, value=value) for name, value in env.items()
            ]
        if owns_api:
            if (
                find_last_parameter(parameters, ["api-server-count"], tokenized=True)
                == "0"
            ):
                raise ValueError("A Hybrid API task requires API server processes.")
            child = base + self._hybrid_launch_arguments(
                topology, fragments[0], len(fragments)
            )
            child += [
                "--data-parallel-hybrid-lb",
                "--host",
                self._worker.ip,
                "--port",
                str(api.base),
            ]
            container.execution.command, container.execution.args = (
                self._override_entrypoint(child, [], container.execution.command_script)
            )
            self._configure_shutdown_budget(plan, [{'argv': child}])
        else:
            visible = (
                "CUDA_VISIBLE_DEVICES"
                if devices[0].type == "cuda"
                else "ASCEND_RT_VISIBLE_DEVICES"
            )
            tasks = [
                {
                    "name": f"dp{fragment.dp_rank}-node{fragment.node_rank}",
                    "argv": [
                        "python3",
                        "-c",
                        _DEVICE_TASK_EXEC,
                        visible,
                        str(len(devices)),
                        json.dumps(fragment.positions),
                        *base,
                        *self._hybrid_launch_arguments(topology, fragment, 1),
                        "--headless",
                        "--api-server-count",
                        "0",
                    ],
                }
                for fragment in fragments
            ]
            self._configure_rank_supervisor(plan, tasks)
        master = (mi.named_ports or {}).get("_vllm_mp_connecting")
        container.envs = [
            e
            for e in container.envs or []
            if e.name not in ("VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT", "VLLM_PORT")
        ] + [
            ContainerEnv(
                name="VLLM_DP_MASTER_IP", value=mi.worker_ip or self._worker.ip
            )
        ]
        if master:
            container.envs.append(
                ContainerEnv(name="VLLM_DP_MASTER_PORT", value=str(master.base))
            )
        return ModelInstanceWorkload(
            name=plan.name,
            worker_id=self._worker.id,
            state=ModelInstanceWorkloadStateEnum.PENDING,
            component=ModelInstanceComponent(
                kind="vllm_hybrid",
                api_port=api.base if owns_api else None,
                dp_size=len(fragments) if owns_api else None,
            ),
        )

    def _hybrid_launch_arguments(self, topology, fragment, local_dp) -> List[str]:
        mi = self._model_instance
        arguments = [
            "--data-parallel-size",
            str(topology.dp),
            "--data-parallel-size-local",
            str(local_dp),
            "--data-parallel-start-rank",
            str(fragment.dp_rank),
            "--tensor-parallel-size",
            str(topology.tp),
            "--pipeline-parallel-size",
            str(topology.pp),
            "--data-parallel-address",
            mi.worker_ip or self._worker.ip,
            "--data-parallel-rpc-port",
            str(mi.named_ports["_vllm_external_rpc"].base),
        ]
        if topology.nnodes_within_dp > 1:
            store = mi.named_ports.get("_vllm_external_store")
            master = mi.named_ports.get("_vllm_mp_connecting")
            if not store or store.count != topology.dp or not master:
                raise ValueError("Cross-Worker Hybrid ranks require reserved MP ports.")
            arguments += [
                "--distributed-executor-backend",
                "mp",
                "--data-parallel-backend",
                "mp",
                "--nnodes",
                str(topology.dp * topology.nnodes_within_dp),
                "--node-rank",
                str(fragment.dp_rank * topology.nnodes_within_dp + fragment.node_rank),
                "--master-addr",
                mi.worker_ip,
                "--master-port",
                str(store.base),
            ]
        return arguments

    def _configure_external_workload(
        self, plan: WorkloadPlan, command: Optional[List[str]], arguments: List[str]
    ) -> ModelInstanceWorkload:
        """Build one container with all local rank commands, without starting it."""
        mi = self._model_instance
        parameters = normalize_vllm_parameters(
            list(command or []) + arguments, tokenized=True
        )
        validate_managed_http_parameters(parameters, tokenized=True)
        if vllm_lb_mode(parameters, tokenized=True) not in ("internal", "external"):
            raise ValueError("The command must preserve the selected External-LB mode.")
        if (
            mi.role not in (None, "prefill", "decode")
            or vllm_lb_mode(self._model.backend_parameters) != "external"
        ):
            raise ValueError(
                "Managed External-LB requires an External-LB engine instance."
            )
        devices = self._get_selected_gpu_devices()
        if (
            not devices
            or devices[0].type not in ("cuda", "cann")
            or any(d.type != devices[0].type for d in devices)
        ):
            raise ValueError(
                "Managed External-LB requires homogeneous CUDA or Ascend devices."
            )
        members = [mi] + list(mi.distributed_servers.subordinate_workers or [])
        worker_index = [w.worker_id for w in members].index(self._worker.id)
        counts = [
            len(devices) if i == worker_index else len(w.gpu_indexes or [])
            for i, w in enumerate(members)
        ]
        topology = external_lb_parallelism(self._model.backend_parameters, counts)
        if topology.dp > 1:
            config = get_hf_text_config(self._get_pretrained_config())
            if not any(
                getattr(config, key, 0)
                for key in (
                    "n_routed_experts",
                    "num_local_experts",
                    "num_experts",
                    "moe_num_experts",
                )
            ):
                raise ValueError(
                    "Managed vLLM External-LB requires a verified MoE model configuration."
                )
        fragments = external_lb_fragments(counts, topology, worker_index)
        device_type = devices[0].type
        visible_env = (
            "CUDA_VISIBLE_DEVICES"
            if device_type == "cuda"
            else "ASCEND_RT_VISIBLE_DEVICES"
        )
        base = self._external_command(command, arguments)
        ports = mi.ports or []
        rpc = (mi.named_ports or {}).get("_vllm_external_rpc")
        master = (mi.named_ports or {}).get("_vllm_mp_connecting")
        ports = [
            port
            for port in ports
            if not any(
                band.base <= port < band.base + band.count
                for name, band in (mi.named_ports or {}).items()
                if name != "_vllm_external_api"
            )
        ]
        if len(ports) != topology.dp or not rpc or not master:
            raise ValueError(
                "Managed External-LB rank and communication ports must be allocated first."
            )
        tasks, placements = self._external_rank_tasks(
            base,
            devices,
            topology,
            visible_env,
            ports,
            rpc.base,
            fragments,
            members,
            plan.containers[0],
        )
        container = plan.containers[0]
        self._configure_rank_supervisor(plan, tasks)
        container.envs = [
            item
            for item in container.envs or []
            if item.name
            not in ("VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT", "VLLM_PORT")
        ] + [
            ContainerEnv(
                name="VLLM_DP_MASTER_IP", value=mi.worker_ip or self._worker.ip
            ),
            ContainerEnv(name="VLLM_DP_MASTER_PORT", value=str(master.base)),
        ]
        return ModelInstanceWorkload(
            name=plan.name,
            worker_id=self._worker.id,
            state=ModelInstanceWorkloadStateEnum.PENDING,
            dp_rank_placements=placements,
        )

    def _configure_shutdown_budget(self, plan: WorkloadPlan, tasks: List[Dict]) -> int:
        """Let vLLM drain and release devices before parent and container cleanup."""
        container = plan.containers[0]
        env = {item.name: item.value for item in container.envs or []}
        shutdown_timeout = 0
        for task in tasks:
            argv, request_timeout = task['argv'], '0'
            for index, argument in enumerate(argv):
                key, separator, value = argument.partition('=')
                if key.replace('_', '-') == '--shutdown-timeout':
                    request_timeout = (
                        value
                        if separator
                        else (argv[index + 1] if index + 1 < len(argv) else '')
                    )
            worker_timeout = {**env, **task.get('env', {})}.get(
                'VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS', '5'
            )
            values = []
            for name, value in (
                ('--shutdown-timeout', request_timeout),
                ('VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS', worker_timeout),
            ):
                try:
                    parsed = int(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{name} must be a non-negative integer') from exc
                if parsed < 0:
                    raise ValueError(f'{name} must be a non-negative integer')
                values.append(parsed)
            # vLLM's DP Supervisor reserves five seconds beyond child shutdown.
            shutdown_timeout = max(shutdown_timeout, max(values) + 5)
        # Reserve separate windows for forced process reaping and container exit.
        plan.termination_grace_period_seconds = max(
            plan.termination_grace_period_seconds, shutdown_timeout + 10
        )
        logger.info(
            'vLLM shutdown budget: graceful=%ss, cleanup=5s, container=%ss',
            shutdown_timeout,
            plan.termination_grace_period_seconds,
        )
        return shutdown_timeout

    def _configure_rank_supervisor(self, plan, tasks) -> None:
        """Keep every local compute child under the container's process lifecycle."""
        container = plan.containers[0]
        shutdown_timeout = self._configure_shutdown_budget(plan, tasks)
        container.files = list(container.files or []) + [
            ContainerFile(
                path="/gpustack/supervisor.py",
                mode=0o444,
                content=Path(__file__).with_name("supervisor.py").read_text(),
            ),
            ContainerFile(
                path="/gpustack/tasks.json",
                mode=0o444,
                content=json.dumps(
                    {
                        "tasks": tasks,
                        "shutdown_timeout": shutdown_timeout,
                        "cleanup_timeout": 5,
                    }
                ),
            ),
        ]
        container.execution.command, container.execution.args = (
            self._override_entrypoint(
                ["python3", "/gpustack/supervisor.py", "/gpustack/tasks.json"],
                [],
                container.execution.command_script,
            )
        )

    @staticmethod
    def _external_command(
        command: Optional[List[str]],
        arguments: List[str],
        *,
        keep_api_server_count=False,
    ) -> List[str]:
        """Keep non-managed options from a direct vllm serve command."""
        argv = _vllm_command_argv(command, arguments, managed=True)
        if (
            len(argv) < 3
            or Path(argv[0]).name not in _VLLM_ENTRYPOINTS
            or argv[1] != "serve"
            or any(token in {"&&", "||", "|", ";", ">", "<", "&"} for token in argv)
        ):
            raise ValueError(
                "Managed External-LB requires a directly executable vllm serve command."
            )
        if find_last_parameter(
            argv, ["distributed-executor-backend"], tokenized=True
        ) not in (
            None,
            "mp",
            "uni",
        ) or find_last_parameter(
            argv, ["data-parallel-backend"], tokenized=True
        ) not in (
            None,
            "mp",
        ):
            raise ValueError(
                "Managed External-LB requires local multiprocessing executors."
            )
        managed_keys = {
            *_MANAGED_PARALLEL_SHORT_OPTIONS,
            "--port",
            "--host",
            "--data-parallel-rank",
            "--data-parallel-start-rank",
            "--data-parallel-supervisor-port",
            "--data-parallel-size",
            "--data-parallel-size-local",
            "--tensor-parallel-size",
            "--pipeline-parallel-size",
            "--data-parallel-address",
            "--data-parallel-rpc-port",
            "--api-server-count",
            "--data-parallel-rank-local",
            "--node-rank",
            "--nnodes",
            "--master-addr",
            "--master-port",
        }
        if keep_api_server_count:
            managed_keys.remove("--api-server-count")
        base = []
        index = 0
        while index < len(argv):
            token = argv[index]
            key, sep, value = token.partition("=")
            if key in ("--device-ids", "-di"):
                raise ValueError(
                    "Device selection is managed by GPUStack; use the deployment GPU selector."
                )
            if key in managed_keys:
                if not sep and index + 1 < len(argv):
                    value = argv[index + 1]
                if not value or is_parameter_key(value):
                    raise ValueError(f"{key} requires a value.")
                index += 1 if sep else 2
            elif key in _MANAGED_LB_SHORT_FLAGS or key in (
                "--data-parallel-external-lb",
                "--no-data-parallel-external-lb",
                "--headless",
                "--data-parallel-multi-port-external-lb",
                "--data-parallel-hybrid-lb",
                "--no-data-parallel-hybrid-lb",
            ):
                index += 1
                if (
                    not sep
                    and index < len(argv)
                    and argv[index].lower()
                    in (
                        "true",
                        "false",
                        "1",
                        "0",
                        "yes",
                        "no",
                        "on",
                        "off",
                        "t",
                        "f",
                        "y",
                        "n",
                    )
                ):
                    index += 1
            else:
                # The managed builders do not re-emit PCP, so keep its value in place.
                if key == "--pcp":
                    token = f"--prefill-context-parallel-size{sep}{value}"
                base.append(token)
                index += 1
        return base

    def _external_rank_tasks(
        self,
        base,
        devices,
        topology,
        visible_env,
        ports,
        rpc_port,
        fragments,
        members,
        container,
    ):
        """Describe rank commands and host placements for the allocated device pool."""
        tasks, placements = [], []
        for fragment in fragments:
            rank, node = fragment.dp_rank, fragment.node_rank
            positions = fragment.positions
            child = base + [
                "--data-parallel-external-lb",
                "--data-parallel-size",
                str(topology.dp),
                "--data-parallel-rank",
                str(rank),
                "--data-parallel-size-local",
                "1",
                "--tensor-parallel-size",
                str(topology.tp),
                "--pipeline-parallel-size",
                str(topology.pp),
                "--data-parallel-address",
                self._model_instance.worker_ip or self._worker.ip,
                "--data-parallel-rpc-port",
                str(rpc_port),
                "--api-server-count",
                "0" if node else "1",
            ]
            if topology.nnodes_within_dp > 1:
                store = (self._model_instance.named_ports or {}).get(
                    "_vllm_external_store"
                )
                if store is None or store.count != topology.dp:
                    raise ValueError(
                        "Cross-Worker ranks require a reserved MP store port band"
                    )
                # Multi-node initialization joins the complete world across DP.
                # Every fragment must rendezvous with global rank zero.
                child += [
                    "--distributed-executor-backend",
                    "mp",
                    "--data-parallel-backend",
                    "mp",
                    "--nnodes",
                    str(topology.dp * topology.nnodes_within_dp),
                    "--node-rank",
                    str(rank * topology.nnodes_within_dp + node),
                    "--master-addr",
                    members[0].worker_ip,
                    "--master-port",
                    str(store.base),
                ]
            if node:
                child.append("--headless")
            else:
                child += ["--host", self._worker.ip, "--port", str(ports[rank])]
            task_env = {}
            if self._model_instance.role in ("prefill", "decode"):
                child, task_env = self._external_pd_rank(
                    child, rank, ports[rank], container
                )
            tasks.append(
                {
                    "name": f"dp{rank}-node{node}",
                    "env": task_env,
                    "argv": [
                        "python3",
                        "-c",
                        _DEVICE_TASK_EXEC,
                        visible_env,
                        str(len(devices)),
                        json.dumps(positions),
                        *child,
                    ],
                }
            )
            placements.append(
                DPRankPlacement(
                    dp_rank=rank,
                    node_rank=node,
                    gpu_indexes=[devices[i].index for i in positions],
                    api_port=ports[rank] if node == 0 else None,
                    ready=False if node == 0 else None,
                )
            )
        return tasks, placements

    def _external_pd_rank(self, argv, rank, port, container):
        """Render one logical engine's connector state after final argv composition."""
        return self._managed_pd_endpoint(argv, port, container, dp_rank=rank)

    def _managed_pd_endpoint(self, argv, port, container, *, dp_rank=None):
        """Validate the connector endpoint shared by managed PD launch modes."""
        injection = self._pd_injection(dp_rank=dp_rank, port=port)
        arguments = list(argv)
        if injection is not None:
            arguments = injection.apply_kv_transfer_override(arguments)
        positions = [
            index
            for index, token in enumerate(arguments)
            if token.split("=", 1)[0].replace("_", "-") == "--kv-transfer-config"
        ]
        if not positions:
            arguments += injection.args if injection else []
            positions = [
                index
                for index, token in enumerate(arguments)
                if token.split("=", 1)[0].replace("_", "-") == "--kv-transfer-config"
            ]
        if not positions:
            raise ValueError("Managed PD requires a KV transfer descriptor")
        index = positions[-1]
        equal = "=" in arguments[index]
        raw = arguments[index].split("=", 1)[1] if equal else arguments[index + 1]
        descriptor = json.loads(raw)
        if dp_rank is not None:
            self._pd_engine_identity(
                descriptor, managed_pd_engine_id(self._model_instance, dp_rank)
            )
        mode_name = str(
            getattr(getattr(self._model, "disaggregation", None), "mode", "")
        )
        if mode_name == "vllm-ascend-mooncake":
            from gpustack.server.pd.mode_catalog import get_pd_mode

            band = (self._model_instance.named_ports or {}).get("kv_port")
            if band is None:
                raise ValueError("Managed PD requires a reserved connector KV port")
            connectors = set(get_pd_mode(mode_name).connector_variants.values())
            self._pd_reserved_kv_port(descriptor, band.base, connectors)
        encoded = json.dumps(descriptor, separators=(",", ":"))
        if equal:
            arguments[index] = "--kv-transfer-config=" + encoded
        else:
            arguments[index + 1] = encoded
        variables = self._template_variables(port=port)
        if dp_rank is not None:
            variables["dp_rank"] = dp_rank
        env = dict(injection.env) if injection else {}
        if injection:
            variables.update(injection.variables)
        supplied = render_values(self._model_env_for_launch(injection), variables) or {}
        endpoint_overrides = [
            name
            for name in (
                *NIXL_SIDE_CHANNEL_ENV,
                _MOONCAKE_BOOTSTRAP_PORT_ENV,
                "HCCL_IF_IP",
            )
            if name in env and name in supplied and supplied[name] != env[name]
        ]
        if _MOONCAKE_BOOTSTRAP_PORT_ENV in endpoint_overrides and (
            _router_uses_reserved_bootstrap_port(self._model_spec or self._model)
        ):
            raise ValueError(
                f"{_MOONCAKE_BOOTSTRAP_PORT_ENV} must use the reserved Mooncake "
                "bootstrap port advertised by the managed Router"
            )
        if endpoint_overrides:
            logger.warning(
                "Instance %s%s overrides GPUStack's PD connector defaults for %s. "
                "The engine will use the configured values.",
                self._model_instance.id,
                f" DP rank {dp_rank}" if dp_rank is not None else "",
                ", ".join(endpoint_overrides),
            )
        env.update(supplied)
        for path, content in (injection.files if injection else {}).items():
            rank_path = (
                f"/gpustack/pd/dp{dp_rank}/{path.lstrip('/')}"
                if dp_rank is not None
                else path
            )
            arguments = [value.replace(path, rank_path) for value in arguments]
            env = {key: value.replace(path, rank_path) for key, value in env.items()}
            container.files = list(container.files or []) + [
                ContainerFile(path=rank_path, content=content, mode=0o444)
            ]
        return arguments, env

    @staticmethod
    def _pd_reserved_kv_port(descriptor, port, connectors):
        if descriptor.get("kv_connector") in connectors:
            if descriptor.get("kv_port", port) != port:
                raise ValueError(
                    "KV port conflicts with the reserved connector endpoint managed by GPUStack"
                )
            descriptor["kv_port"] = port
        for child in descriptor.get("kv_connector_extra_config", {}).get(
            "connectors", []
        ):
            if isinstance(child, dict):
                VLLMServer._pd_reserved_kv_port(child, port, connectors)

    @staticmethod
    def _pd_engine_identity(descriptor, engine_id):
        """Keep composed children on their logical engine's top-level identity."""
        if not isinstance(descriptor, dict):
            raise ValueError("Managed PD KV transfer configuration must be an object")
        descriptor["engine_id"] = engine_id
        for child in descriptor.get("kv_connector_extra_config", {}).get(
            "connectors", []
        ):
            if isinstance(child, dict):
                VLLMServer._pd_engine_identity(child, engine_id)
                child.pop("engine_id", None)

    def _set_epd_nixl_conv_state_layout(
        self, env: Dict[str, str], command_args: List[str]
    ) -> None:
        # NIXL's three-read transfer requires the dimension-first (DS) layout
        # for the recurrent layers of a hybrid model.
        variable = "VLLM_SSM_CONV_STATE_LAYOUT"
        role = self._model_instance.role
        disaggregation = self._model.disaggregation
        version = get_engine_version(self._model)
        if (
            variable in env
            or role not in (RoleNameEnum.PREFILL, RoleNameEnum.DECODE)
            or disaggregation is None
            or disaggregation.topology != "epd"
            or disaggregation.mode == PDModeEnum.CUSTOM
            or not backend_version_in_range(version, ">=0.32.0")
            or variable in suppressed_environment(find_role(self._model_spec, role))
        ):
            return

        descriptor = descriptor_in(command_args)
        if not descriptor or descriptor.get("kv_connector") != "NixlConnector":
            return
        try:
            model_config = self._get_pretrained_config()
        except RuntimeError as exc:
            logger.debug("Could not detect the model's NIXL state layout: %s", exc)
            return
        if is_hybrid_attention(model_config):
            env[variable] = "DS"

    def _get_configured_env(
        self,
        is_distributed: bool,
        deployment_metadata: Optional[ModelInstanceDeploymentMetadata] = None,
        *,
        topology: Optional["MultinodeTopology"] = None,
        executor_backend: Optional[ExecutorBackend] = None,
    ) -> Dict[str, str]:
        """
        Get environment variables for vLLM service
        """

        # Apply GPUStack's inference environment setup
        env = super()._get_configured_env()

        # Optimize environment variables
        # -- Disable OpenMP parallelism to avoid resource contention, increases model loading.
        env["OMP_NUM_THREADS"] = env.pop("OMP_NUM_THREADS", "1")
        # -- Enable safetensors GPU loading pass-through for faster model loading.
        env["SAFETENSORS_FAST_GPU"] = env.pop("SAFETENSORS_FAST_GPU", "1")
        # -- Observe RUN:AI streamer model loading.
        env["RUNAI_STREAMER_MEMORY_LIMIT"] = env.pop("RUNAI_STREAMER_MEMORY_LIMIT", "0")
        env["RUNAI_STREAMER_LOG_TO_STDERR"] = env.pop(
            "RUNAI_STREAMER_LOG_TO_STDERR", "1"
        )
        env["RUNAI_STREAMER_LOG_LEVEL"] = env.pop("RUNAI_STREAMER_LOG_LEVEL", "INFO")

        # Persist the torch compile cache so repeated starts don't recompile.
        self._set_cache_env(env, "VLLM_CACHE_ROOT", VLLM_CACHE_SUBDIRECTORY)

        # Apply extended KV cache environment variables if enabled
        self._set_extended_kv_cache_env(env)

        # Apply distributed environment variables
        if is_distributed:
            self._set_distributed_env(
                env,
                deployment_metadata,
                topology=topology,
                executor_backend=executor_backend,
            )

        # Apply Ascend-specific environment variables
        if is_ascend(self._get_selected_gpu_devices()):
            self._set_ascend_env(env)

        return env

    def _set_extended_kv_cache_env(self, env: Dict[str, str]):
        """Set up environment variables for extended KV cache.

        Shared mode applies snapshotted provider env vars. Native CPU
        offload uses ``--kv-transfer-config``. Older CUDA/ROCm releases retain
        LMCacheConnectorV1 and its ``LMCACHE_*`` sizing variables.
        """
        extended_kv_cache = self._model.extended_kv_cache
        if not (extended_kv_cache and extended_kv_cache.enabled):
            return

        if extended_kv_cache.is_shared():
            # Shared mode: connector env resolved server-side is snapshotted
            # onto the instance; local CPU cache sizing does not apply.
            cache_config = self._model_instance.cache_config
            if cache_config and cache_config.injected:
                env.update(self._render_cache_injection_env(cache_config.env))
            else:
                reason = (
                    f" Reason: {cache_config.reason}"
                    if cache_config and cache_config.reason
                    else ""
                )
                logger.warning(f"Starting without shared KV cache.{reason}")
            return

        vendor, _, _ = self._get_device_info()
        version = get_engine_version(self._model)
        if not is_vllm_local_kv_cache_vendor_supported(
            vendor
        ) or uses_vllm_native_cpu_offload(vendor, version):
            return

        if extended_kv_cache.chunk_size and extended_kv_cache.chunk_size > 0:
            env["LMCACHE_CHUNK_SIZE"] = str(extended_kv_cache.chunk_size)

        ram_bytes = self._resolve_local_kv_cache_bytes()
        if ram_bytes:
            gib = byte_to_gib(ram_bytes)
            env["LMCACHE_MAX_LOCAL_CPU_SIZE"] = str(
                int(gib) if gib.is_integer() else gib
            )

    def _resolve_local_kv_cache_ranks(self) -> int:
        """Number of local engine ranks sharing this worker's KV cache budget.

        Uses the selected GPU devices when concrete indices are assigned, and
        falls back to the scheduled whole-card claim count (e.g. Kubernetes
        InstanceType deployments where ``gpu_indexes`` is None).
        """
        selected = self._get_selected_gpu_devices()
        if selected:
            return len(selected)

        worker_id = getattr(self._worker, "id", None)
        instance_worker_id = getattr(self._model_instance, "worker_id", None)
        if (
            worker_id is not None
            and instance_worker_id is not None
            and worker_id != instance_worker_id
        ):
            dservers = getattr(self._model_instance, "distributed_servers", None)
            subworkers = (
                dservers.subordinate_workers
                if dservers and dservers.subordinate_workers
                else []
            )
            for subworker in subworkers:
                if subworker.worker_id == worker_id:
                    claim = getattr(subworker, "computed_resource_claim", None)
                    vram = getattr(claim, "vram", None) if claim else None
                    if vram:
                        return max(len(vram), 1)
                    break
            return 1

        return self._whole_card_count()

    def _resolve_local_kv_cache_bytes(
        self, *, vram_bytes: Optional[int] = None
    ) -> Optional[int]:
        """Host RAM the local KV cache may occupy on a worker, in bytes.

        The explicitly configured size wins; otherwise the ratio applies to
        the instance's VRAM claim on this worker. ``None`` when the deployment
        sets neither. Mirrors what the scheduler reserved for the instance
        here (``get_computed_ram_claim``), which is a per-worker figure.
        """
        extended_kv_cache = self._model.extended_kv_cache
        if not extended_kv_cache:
            return None

        if extended_kv_cache.ram_size and extended_kv_cache.ram_size > 0:
            return extended_kv_cache.ram_size * 1024**3

        if extended_kv_cache.ram_ratio and extended_kv_cache.ram_ratio > 0:
            if vram_bytes is None:
                vram_bytes = self._get_total_vram_claim()
            return int(vram_bytes * extended_kv_cache.ram_ratio)

        return None

    def _resolve_multinode_shape(
        self,
        deployment_metadata: ModelInstanceDeploymentMetadata,
    ) -> Optional[str]:
        """Best-effort shape lookup, swallowing inference errors. ``None`` if
        the topology cannot be derived (e.g. user-arg contradictions); the
        actual failure will surface from the command builder where it can be
        attributed to a specific instance."""
        try:
            return cal_multinode_topology(
                self._model_instance,
                deployment_metadata,
                parse_user_parallelism(self._model.backend_parameters, last_wins=True),
            ).shape
        except ValueError:
            return None

    def _check_mp_port_reservation(
        self,
        topology: "MultinodeTopology",
        deployment_metadata: ModelInstanceDeploymentMetadata,
    ) -> None:
        pd = self._is_pd_engine_role()
        if pd and not self._has_reserved_pd_cross_ports(3):
            raise ValueError(
                "Distributed vLLM on MP needs three reserved coordination ports. "
                "Reschedule the deployment to reserve them."
            )
        if topology.shape == "mp_only":
            return

        # Ordinary port planning only sees backend_parameters. Check the wider
        # band if rendering the command introduced DP coordination.
        if not pd and self._resolve_multinode_shape(deployment_metadata) != "mp_only":
            return

        instance = self._model_instance
        band = (instance.named_ports or {}).get("_vllm_mp_connecting")
        if not (
            band
            and instance.ports
            and band.base == instance.ports[-1]
            and band.count >= VLLM_MP_CONNECTING_PORT_COUNT
        ):
            if pd:
                raise ValueError(
                    "vLLM data parallelism needs a reserved MP connecting band. "
                    "Reschedule the deployment to reserve it."
                )
            raise ValueError(
                "vLLM data parallelism needs more reserved ports. Set the "
                "parallelism sizes to literal integers in backend_parameters "
                "so the worker can reserve them before launch. Remove the "
                "corresponding flags from run_command if present."
            )

    def _has_reserved_pd_cross_ports(self, count: int) -> bool:
        instance = self._model_instance
        # The API is first and the connecting base is last. Connector ports
        # can also occupy the middle slots, and are identified by their bands.
        cross_ports = (instance.ports or [])[1:-1][:count]
        return len(cross_ports) == count and not any(
            band.base <= port < band.base + band.count
            for band in (instance.named_ports or {}).values()
            for port in cross_ports
        )

    def _set_distributed_env(
        self,
        env: Dict[str, str],
        deployment_metadata: Optional[ModelInstanceDeploymentMetadata] = None,
        *,
        topology: Optional["MultinodeTopology"] = None,
        executor_backend: Optional[ExecutorBackend] = None,
    ):
        """
        Set up environment variables for distributed execution.
        """
        # Configure Internal communication IP and port.
        # see https://docs.vllm.ai/en/stable/configuration/env_vars.html.
        env["VLLM_HOST_IP"] = self._worker.ip

        ports = self._model_instance.ports or []
        executor_backend = executor_backend or self._executor_backend()
        if executor_backend == "mp":
            # VLLM_DP_MASTER_PORT belongs to the DP coordinator path
            # (vllm-project/vllm#42585). mp_only has dp=1 and no DP master,
            # so injecting it would bind a port for nobody to use.
            shape = topology.shape if topology else None
            if shape is None and deployment_metadata is not None:
                shape = self._resolve_multinode_shape(deployment_metadata)
            if shape in ("dp_only", "nested") and ports:
                env["VLLM_DP_MASTER_PORT"] = str(ports[-1])
            # Only dp_only needs a reserved start port for vLLM's TCPStore
            # (#5657); with nnodes > 1 that port comes from --master-port, and a
            # shared start port makes cross-node WorkerProcs racing for their
            # XPUB socket collide (#6019).
            if shape == "dp_only" and len(ports) > 3:
                env["VLLM_PORT"] = str(ports[3])
        else:
            if ports:
                env["VLLM_PORT"] = str(ports[-1])
            env["RAY_LOG_TO_STDERR"] = env.pop("RAY_LOG_TO_STDERR", "0")
            env["RAY_BACKEND_LOG_LEVEL"] = env.pop("RAY_BACKEND_LOG_LEVEL", "warning")

        super()._set_distributed_env(env)

    def _speculative_config(self) -> Optional[Dict[str, Any]]:
        """The speculative config the deployment's speculative_config sets,
        as vLLM's --speculative-config holds it; None without one."""
        speculative_config: SpeculativeConfig = self._model.speculative_config
        if not speculative_config or not speculative_config.enabled:
            return None

        # GPUStack's names are vLLM's; any other is vLLM's own method name.
        method = speculative_config.algorithm
        draft_model = speculative_config.draft_model and self._draft_model_path
        # Without a method, vLLM takes it from the draft model's config.
        if not method and not draft_model:
            return None

        sp_dict: Dict[str, Any] = {}
        if method:
            sp_dict["method"] = method
        if speculative_config.num_draft_tokens:
            sp_dict["num_speculative_tokens"] = speculative_config.num_draft_tokens
        if speculative_config.ngram_max_match_length:
            sp_dict["prompt_lookup_max"] = speculative_config.ngram_max_match_length
        if speculative_config.ngram_min_match_length:
            sp_dict["prompt_lookup_min"] = speculative_config.ngram_min_match_length
        if draft_model:
            sp_dict["model"] = draft_model
        return sp_dict

    def _get_speculative_arguments(self) -> List[str]:
        """
        Get speculative arguments for vLLM.
        """
        sp_dict = self._speculative_config()
        if sp_dict is None:
            return []
        return [
            "--speculative-config",
            json.dumps(sp_dict),
        ]

    def _get_total_vram_claim(self) -> int:
        """
        Calculate total VRAM claim for the model instance on current worker.
        """
        vram = 0
        computed_resource_claim = self._model_instance.computed_resource_claim
        if self._worker.id != self._model_instance.worker_id:
            dservers = self._model_instance.distributed_servers
            subworkers = (
                dservers.subordinate_workers
                if dservers and dservers.subordinate_workers
                else []
            )
            for subworker in subworkers:
                if subworker.worker_id == self._worker.id:
                    computed_resource_claim = subworker.computed_resource_claim
                    break

        if not computed_resource_claim:
            return vram

        for vram_claim in (computed_resource_claim.vram or {}).values():
            vram += vram_claim

        return vram

    def _build_command_args(
        self,
        port: int,
        is_distributed: bool,
        entrypoint: Optional[List[str]] = None,
        deployment_metadata: Optional[ModelInstanceDeploymentMetadata] = None,
        *,
        env: Optional[Dict[str, str]] = None,
        ctx: Optional[_VLLMArgsContext] = None,
    ) -> Tuple[List[str], List[str]]:
        """
        Build vLLM command arguments for container execution.

        Returns:
            A tuple of (full_arguments, injected_backend_parameters) where
            injected_backend_parameters contains only the arguments automatically
            added by GPUStack, excluding the entrypoint/model path and
            user-specified backend parameters.
        """
        ctx = ctx or self._make_args_context(
            port, is_distributed, entrypoint, deployment_metadata
        )
        self._native_sleep_enabled = False
        entrypoint = ctx.entrypoint
        arguments = ctx.generated_arguments
        legacy_launch = get_model_instance_workloads(self._model_instance) is None
        direct_launch = legacy_launch and (
            not entrypoint or Path(entrypoint[0]).name in _VLLM_ENTRYPOINTS
        )
        parallelism_parameters = ctx.parallelism_arguments
        arguments.extend(self._build_omni_arguments(ctx))
        if not self._should_skip_auto_tp(
            ctx, parallelism_parameters, legacy_launch=legacy_launch
        ):
            arguments.extend(
                get_auto_parallelism_arguments(
                    parallelism_parameters,
                    self._model_instance,
                    ctx.is_distributed,
                    ctx.deployment_metadata,
                    legacy_launch=legacy_launch,
                    executor_backend=ctx.executor_backend,
                    tokenized=True,
                )
            )
        arguments.extend(self._get_speculative_arguments())
        arguments.extend(
            get_access_log_arguments(
                self._model.backend_parameters, get_engine_version(self._model)
            )
        )
        arguments.extend(
            get_cache_report_arguments(
                self._model.backend_parameters, get_engine_version(self._model)
            )
        )
        arguments.extend(self._build_ray_distributed_arguments(ctx))
        arguments.extend(self._build_mp_multinode_arguments(ctx))
        # Check and size the cache against the same tokens appended to the command.
        user_backend_parameters = ctx.user_arguments
        cache_args = self._build_extended_kv_cache_arguments(ctx)
        arguments.extend(cache_args)
        arguments.extend(self._build_ascend_310p_arguments(ctx))

        extend_vllm_mounted_lora_arguments(
            arguments,
            self._model_instance.mounted_loras,
            self._model.name,
            user_backend_parameters,
            entrypoint=entrypoint,
            managed=not legacy_launch,
            tokenized=True,
        )

        # The deployment's request priority switch reaches the engine here:
        # priority scheduling on, unless the deployment set the policy itself.
        # An omni model is not known to take a priority.
        if (
            request_priority_injection_enabled(self._model)
            and not ctx.is_omni
            # An engine from before the flag would not start with it.
            and engine_version_schedules_by_priority(
                "vllm", get_engine_version(self._model)
            )
        ):
            extend_vllm_priority_scheduling_arguments(
                arguments, self._model.backend_parameters
            )

        # Inject user-defined backend parameters
        if (
            env is not None
            and entrypoint == ["vllm", "serve"]
            and ctx.uses_default_command
            and not self._model.run_command
            and not ctx.is_omni
        ):
            arguments.extend(
                self._get_observability_arguments(user_backend_parameters, env)
            )
            sleep_arguments = (
                self._get_sleep_arguments(env, user_backend_parameters)
                if not ctx.is_distributed
                else []
            )
            if sleep_arguments:
                # Override even recipe defaults. Report the host with the other
                # injected parameters so local consumers know the launch address.
                arguments, _ = extract_flag_arguments(arguments, "--host")
                user_backend_parameters, _ = extract_flag_arguments(
                    user_backend_parameters, "--host"
                )
                arguments, _ = extract_flag_arguments(arguments, ENABLE_SLEEP_MODE)
                user_backend_parameters, _ = extract_flag_arguments(
                    user_backend_parameters, ENABLE_SLEEP_MODE
                )
                arguments.extend(["--host", self._sleep_host])
            arguments.extend(sleep_arguments)
            if not sleep_arguments:
                arguments.extend(self._get_fast_load_arguments(env))
            arguments.extend(self._get_pool_memory_arguments(user_backend_parameters))
        if (
            env is not None
            and not self._native_sleep_enabled
            and VLLM_SLEEP_DEV_MODE_ENV in env
        ):
            env[VLLM_SLEEP_DEV_MODE_ENV] = "0"
        arguments.extend(user_backend_parameters)

        extend_args_no_exist(
            arguments,
            ("--host", self._worker.ip),
            ("--port", str(ctx.port)),
            ("--served-model-name", self._model_instance.model_name),
        )

        # Compose after cache injection and user parameters have contributed
        # their descriptors, so the engine receives one --kv-transfer-config.
        # Both PD roles put the PD connector first and the cache second. Passing
        # the cache descriptor identifies its origin independently of flag order.
        arguments = compose_kv_transfer_config(
            arguments,
            getattr(self._model_instance, "role", None),
            cache_first=descriptor_in(cache_args),
            top_level_only=_top_level_only_keys(
                self._model, backend_family=self._backend_family
            ),
        )
        # Likewise one --speculative-config: the deployment's, with what the
        # user's parameters add to or set otherwise in it. The user's own
        # flags are then in it, no longer among the parameters told apart
        # below.
        composed = compose_speculative_config(arguments, self._speculative_config())
        if composed is not arguments:
            user_backend_parameters = without_speculative_config(
                user_backend_parameters
            )
        arguments = composed
        if self._sleeps_on_ascend():
            composed = with_plain_weights(arguments, get_engine_version(self._model))
            if composed is not arguments:
                # What the user gave is part of the one the engine gets.
                user_backend_parameters = without_additional_config(
                    user_backend_parameters
                )
            arguments = composed

        injected = self._get_injected_backend_parameters(
            arguments, user_backend_parameters, entrypoint
        )
        # Identify user parameters in their original spelling before expanding
        # aliases in both the launch command and its recorded injected options.
        if direct_launch:
            arguments = _expand_vllm_parallel_aliases(arguments)
            injected = _expand_vllm_parallel_aliases(injected)
        return arguments, injected

    def _sleep_loopback(self, parameters: List[str]) -> Optional[str]:
        """Choose an HTTP host only if no remote peer needs the engine socket."""
        instance = self._model_instance
        if (
            getattr(self._worker, "proxy_mode", None)
            not in (
                ModelInstanceProxyModeEnum.WORKER,
                ModelInstanceProxyModeEnum.TUNNEL,
            )
            or instance.role
            or instance.group_id
            or instance.spans_workers
            or get_model_instance_workloads(instance) is not None
        ):
            return None
        _, requested = extract_flag_arguments(parameters, "--host")
        if requested:
            host = find_last_parameter(requested, ["host"], tokenized=True)
            if host != "localhost":
                return loopback_host(host)
        return "::1" if ":" in self._worker.ip else "127.0.0.1"

    def _get_sleep_arguments(
        self, env: Dict[str, str], parameters: Optional[List[str]] = None
    ) -> List[str]:
        parameters = (
            flatten_to_argv(self._model.backend_parameters)
            if parameters is None
            else parameters
        )
        host = self._sleep_loopback(parameters)
        if host is None or not self._enable_native_sleep():
            if host is None and (
                sleep_enabled(self._model) or sleeps_in_pool(self._model_instance)
            ):
                logger.warning(
                    "Model instance %s cannot isolate its HTTP listener for vLLM Sleep; "
                    "it will stop when scaled down",
                    self._model_instance.name,
                )
            if VLLM_SLEEP_DEV_MODE_ENV in env:
                env[VLLM_SLEEP_DEV_MODE_ENV] = "0"
            return []
        self._sleep_host = host
        if self._sleeps_on_ascend():
            if wants_expandable_segments(self._model.env):
                logger.info(
                    "Turning expandable segments off for %s, which cannot sleep "
                    "with them.",
                    self._model_instance.name,
                )
            env.update(ascend_sleep_environment(env, get_engine_version(self._model)))
        env[VLLM_SLEEP_DEV_MODE_ENV] = "1"
        return [ENABLE_SLEEP_MODE]

    def _sleeps_on_ascend(self) -> bool:
        """Whether the engine is started so that it can sleep, on Ascend."""
        return self._native_sleep_enabled and any(
            device.type == "cann" for device in self._get_selected_gpu_devices() or []
        )

    def _get_pool_memory_arguments(self, user_parameters: List[str]) -> List[str]:
        """Hold the engine of a resource pool to the share of the GPU it claims.

        The default share of vLLM differs between versions. In a pool, others
        that sleep on the GPU count on the rest.
        """
        claim = self._model_instance.computed_resource_claim
        if claim is None or not claim.gpu_uuids or not claim.vram:
            return []
        settles_it = ["gpu-memory-utilization", "gpu_memory_utilization", "config"]
        if find_parameter(user_parameters, settles_it) is not None:
            return []
        status = self._worker.status
        totals = {
            device.index: device.memory.total
            for device in (status and status.gpu_devices) or []
            if device.memory is not None and device.memory.total
        }
        share = DEFAULT_GPU_MEMORY_UTILIZATION
        if any(
            vram != int(totals.get(index, 0) * share)
            for index, vram in claim.vram.items()
        ):
            # What it claims is not a share of the GPU.
            return []
        return [f"--gpu-memory-utilization={share}"]

    def _get_fast_load_arguments(self, env: Dict[str, str]) -> List[str]:
        """Have vLLM read the weights with fastsafetensors where that is safe."""
        name = self._model_instance.name
        reason = self._fast_load_obstacle()
        if reason is not None:
            logger.info(
                f"Loading the weights of {name} the default way, not with "
                f"{fast_load.PACKAGE}: {reason}."
            )
            return []
        env.setdefault(fast_load.QUEUE_SIZE_ENV, fast_load.QUEUE_SIZE)
        logger.info(f"Loading the weights of {name} with {fast_load.PACKAGE}.")
        return [fast_load.LOAD_FORMAT_ARGUMENT]

    def _fast_load_obstacle(self) -> Optional[str]:
        """Why the replica loads its weights the default way.

        Never asked for a replica that may sleep, because one that sleeps at
        level 2 reads its weights again while it wakes.
        """
        instance = self._model_instance
        dependencies = getattr(self, "_resolved_image_dependencies", None)
        if not (dependencies or {}).get(fast_load.PACKAGE):
            return f"the engine image is not known to contain {fast_load.PACKAGE}"
        speculative = self._model.speculative_config
        if speculative is not None and speculative.enabled:
            return "a draft model would be read the same way"
        servers = instance.distributed_servers
        if instance.worker_id != self._worker.id or (
            servers is not None and servers.subordinate_workers
        ):
            # The other workers' GPUs cannot be seen from here.
            return "the replica is spread over several workers"
        reason = fast_load.unsupported_reason(
            [device.type for device in self._get_selected_gpu_devices()],
            self._model.backend_parameters or [],
            self._model.env,
            instance.resolved_path,
        )
        if reason is not None:
            return reason
        if not (self._config and self._config.log_dir):
            return "the worker keeps no logs to remember a failed start in"
        if fast_load.failed_before(
            os.path.join(self._config.log_dir, "serve"), instance.id
        ):
            return "the replica failed to start with it before"
        try:
            sizes = [
                f.stat().st_size
                for f in fast_load.safetensors_files(instance.resolved_path)
            ]
        except OSError as e:
            return f"the weights cannot be read: {e}"
        claim = instance.computed_resource_claim
        return fast_load.room_shortage(
            (claim.vram or {}) if claim else {},
            instance.gpu_indexes or [],
            sizes,
            fast_load.free_gpu_memory(),
        )

    def _get_observability_arguments(
        self, user_args: List[str], env: Dict[str, str]
    ) -> List[str]:
        config = self._config
        trace_endpoint = self._engine_trace_endpoint()
        log_enabled = log_export_configured(config)
        if not (log_enabled or trace_endpoint) or env.get("PYPI_PACKAGES_INSTALL"):
            return []

        options = {
            argument.partition("=")[0]
            for argument in normalize_vllm_parameters(user_args, tokenized=True)
        }
        if "--config" in options:
            return []

        engine_version = get_engine_version(self._model)
        arguments: List[str] = []
        # --enable-log-requests was introduced in vLLM 0.10.1.
        if (
            log_enabled
            and version_in_range(engine_version or "", ">=0.10.1")
            and not env.get("VLLM_LOGGING_CONFIG_PATH")
            and options.isdisjoint(
                (
                    "--enable-log-requests",
                    "--no-enable-log-requests",
                    "--disable-log-requests",
                    "--no-disable-log-requests",
                    "--enable-log-outputs",
                    "--max-log-len",
                )
            )
        ):
            # Keep prompt text and token IDs empty even at DEBUG.
            arguments.extend(["--enable-log-requests", "--max-log-len", "0"])
        # vLLM bundled OpenTelemetry dependencies in default builds starting in 0.17.0.
        # Restrict auto-injection to managed runner images so custom images without
        # OTel packages do not fail at startup.
        if (
            trace_endpoint
            and getattr(self, "_resolved_runner_image", False)
            and version_in_range(engine_version or "", ">=0.17.0")
            and "--otlp-traces-endpoint" not in options
            and allows_managed_engine_tracing(env)
        ):
            if _uses_vllm_rust_frontend(env) and not _rust_frontend_supports_tracing(
                engine_version
            ):
                logger.info(
                    "Skipping automatic engine tracing for instance %s because "
                    "VLLM_USE_RUST_FRONTEND=%s does not support --otlp-traces-endpoint",
                    self._model_instance.name,
                    env.get("VLLM_USE_RUST_FRONTEND"),
                )
            else:
                arguments.extend(["--otlp-traces-endpoint", trace_endpoint])
                self._set_engine_trace_headers(env)
                set_engine_trace_service_name(env, "vllm", self._model_instance.role)
                set_engine_trace_instance(
                    env,
                    self._model_instance.id,
                    self._model_instance.name,
                    self._model_instance.model_id,
                    self._model_instance.role,
                )
        return arguments

    def _make_args_context(
        self,
        port: int,
        is_distributed: bool,
        entrypoint: Optional[List[str]],
        deployment_metadata: Optional[ModelInstanceDeploymentMetadata],
    ) -> _VLLMArgsContext:
        arguments, uses_default_command = self.build_versioned_command_args(
            [self._model_path]
        )
        user_arguments = self._flatten_backend_param()
        is_omni = is_omni_model(self._model, backend_family=self._backend_family)
        # Entrypoint flags precede the rendered command and user overrides,
        # even when the default command supplies only the model path.
        planned_parameters = normalize_vllm_parameters(self._model.backend_parameters)
        pd = self._is_pd_engine_role()
        managed = get_model_instance_workloads(self._model_instance) is not None
        entrypoint_flags = any(arg.startswith("-") for arg in entrypoint or [])
        use_command = not is_omni and (
            pd or (not managed and (not uses_default_command or entrypoint_flags))
        )
        parameters = planned_parameters
        if use_command:
            command = [] if uses_default_command else arguments
            effective = normalize_vllm_parameters(
                [*(entrypoint or []), *command, *user_arguments], tokenized=True
            )
            if pd and not manual_dp_enabled(self._model.env):
                validate_pd_lb_command(effective, self._model.backend_parameters)
            if not managed:
                parameters = effective
        executor_backend = self._executor_backend(parameters)
        if pd and is_distributed and not managed:
            planned_executor = getattr(
                self._model_instance.distributed_servers, "vllm_executor_backend", None
            )
            if planned_executor is not None and planned_executor != executor_backend:
                raise ValueError(
                    f"vLLM executor changed from {planned_executor} to {executor_backend} "
                    "after placement. Reschedule the deployment to apply the change."
                )
        if use_command and not managed and is_distributed and executor_backend == "ray":
            self._check_ray_port_reservation(parameters, planned_parameters)
        topology: Optional[MultinodeTopology] = None
        if (
            is_distributed
            and (
                not managed
                or vllm_lb_mode(self._model.backend_parameters) != "multi_port_external"
            )
            and executor_backend == "mp"
            and deployment_metadata is not None
        ):
            topology = cal_multinode_topology(
                self._model_instance,
                deployment_metadata,
                parse_user_parallelism(parameters, last_wins=True, tokenized=True),
            )
            if use_command and not managed:
                self._check_mp_port_reservation(topology, deployment_metadata)
        return _VLLMArgsContext(
            port=port,
            is_distributed=is_distributed,
            executor_backend=executor_backend,
            topology=topology,
            is_omni=is_omni,
            entrypoint=entrypoint,
            deployment_metadata=deployment_metadata,
            generated_arguments=arguments,
            user_arguments=user_arguments,
            parallelism_arguments=parameters,
            uses_default_command=uses_default_command,
        )

    def _is_pd_engine_role(self) -> bool:
        return getattr(self._model, "disaggregation", None) is not None and getattr(
            self._model_instance, "role", None
        ) in (RoleNameEnum.ENCODER, RoleNameEnum.PREFILL, RoleNameEnum.DECODE)

    def _executor_backend(
        self, arguments: Optional[List[str]] = None
    ) -> ExecutorBackend:
        if arguments is not None and self._is_pd_engine_role():
            return vllm_executor_backend(
                normalize_vllm_parameters(arguments, tokenized=True),
                self._model.backend,
                self._model.backend_version,
                self._model.image_name,
                tokenized=True,
            )
        return model_executor_backend(
            self._model, role=getattr(self._model_instance, "role", None)
        )

    def _check_ray_port_reservation(
        self, parameters: List[str], planned_parameters: List[str]
    ) -> None:
        if not ray_dp_requires_rpc_port(parameters):
            return
        if self._is_pd_engine_role():
            if not self._has_reserved_pd_cross_ports(1):
                raise ValueError(
                    "Distributed vLLM on Ray needs a reserved DP RPC port. "
                    "Reschedule the deployment to reserve it."
                )
        elif not ray_dp_requires_rpc_port(planned_parameters):
            raise ValueError(
                "Distributed vLLM on Ray needs a dedicated DP RPC port. Set "
                "--data-parallel-size (--dp) to a literal integer in "
                "backend_parameters to reserve it. Remove the flag from "
                "run_command if present."
            )

    def _build_omni_arguments(self, ctx: _VLLMArgsContext) -> List[str]:
        if not ctx.is_omni:
            return []
        if find_bool_parameter(self._model.backend_parameters, ["omni"]):
            return []
        return ["--omni"]

    def _should_skip_auto_tp(
        self,
        ctx: _VLLMArgsContext,
        parallelism_parameters: Optional[List[str]],
        *,
        legacy_launch: bool,
    ) -> bool:
        if not ctx.is_omni:
            if (not legacy_launch and not self._is_pd_engine_role()) or (
                ctx.is_distributed and ctx.executor_backend == "mp"
            ):
                return False
            # Prefill context parallelism consumes ranks of its own. MP uses
            # the full topology to derive TP, including this dimension.
            flat = parse_user_parallelism(
                parallelism_parameters, last_wins=True, tokenized=True
            )
            return (flat.pcp or 1) > 1

        if ctx.is_distributed:
            return False

        # Respect the actual rendered layout even when the executable
        # requires its original option spelling or values depend on placement.
        if legacy_launch:
            flat = parse_user_parallelism(
                [*ctx.generated_arguments, *ctx.user_arguments],
                last_wins=True,
                tokenized=True,
            )
            if any(v is not None for v in (flat.tp, flat.pp, flat.dp, flat.pcp)):
                return True

        return self._should_skip_auto_omni_tp(
            [*ctx.generated_arguments, *(parallelism_parameters or [])]
        )

    def _should_skip_auto_omni_tp(
        self, declared_arguments: Optional[List[str]]
    ) -> bool:
        """Return True when auto ``--tensor-parallel-size`` injection must be skipped.

        vLLM-Omni deployments with explicit stage device configs (multi-stage
        pipelines or single-stage deploy configs that pin ``devices``, such as
        ``vibevoice``) fail startup validation if GPUStack injects a flat
        ``--tensor-parallel-size`` whose degree differs from the stage's
        configured devices.
        """
        pretrained_cfg = None
        model_index = None
        model_path = getattr(self, "_model_path", None)
        if model_path and os.path.isdir(model_path):
            cfg_file = os.path.join(model_path, "config.json")
            if os.path.isfile(cfg_file):
                try:
                    with open(cfg_file, "r", encoding="utf-8") as f:
                        raw_cfg = json.load(f)
                    if isinstance(raw_cfg, dict):
                        pretrained_cfg = SimpleNamespace(**raw_cfg)
                except Exception as e:
                    logger.debug("Failed to read omni config %s: %s", cfg_file, e)
            idx_file = os.path.join(model_path, "model_index.json")
            if os.path.isfile(idx_file):
                try:
                    with open(idx_file, "r", encoding="utf-8") as f:
                        raw_idx = json.load(f)
                    if isinstance(raw_idx, dict):
                        model_index = raw_idx
                except Exception as e:
                    logger.debug("Failed to read omni model index %s: %s", idx_file, e)

        platform = "cuda"
        try:
            devices = self._get_selected_gpu_devices()
            if devices:
                platform = resolve_omni_platform(devices[0])
        except Exception as e:
            logger.debug("Failed to resolve omni platform from GPU devices: %s", e)

        return should_skip_auto_omni_tp(
            self._model,
            declared_arguments or [],
            pretrained_config=pretrained_cfg,
            model_index=model_index,
            platform=platform,
        )

    def _distributed_parameters(self, ctx: _VLLMArgsContext) -> List[str]:
        parameters = getattr(ctx, "parallelism_arguments", None)
        if parameters is None:
            return normalize_vllm_parameters(self._model.backend_parameters)
        return parameters

    def _declared_executor(self, ctx: _VLLMArgsContext) -> Optional[str]:
        if self._is_pd_engine_role():
            return vllm_executor_parameter(
                self._distributed_parameters(ctx), tokenized=True
            )
        return vllm_executor_parameter(self._model.backend_parameters)

    def _build_ray_distributed_arguments(self, ctx: _VLLMArgsContext) -> List[str]:
        """
        Ray sidecar path only: default --distributed-executor-backend to ray and
        default DP backend to ray when user-specified DP > 1.
        """
        if (
            (
                get_model_instance_workloads(self._model_instance) is not None
                and vllm_lb_mode(self._model.backend_parameters)
                == "multi_port_external"
            )
            or not ctx.is_distributed
            or ctx.executor_backend != "ray"
        ):
            return []

        parameters = self._distributed_parameters(ctx)
        arguments: List[str] = []
        if self._declared_executor(ctx) is None:
            arguments.extend(["--distributed-executor-backend", "ray"])
        if ray_dp_requires_rpc_port(parameters):
            dpb = find_last_parameter(
                parameters, ["data-parallel-backend", "dpb"], tokenized=True
            )
            if dpb is None:
                arguments.extend(["--data-parallel-backend", "ray"])
            # ports[1] is reserved for DP RPC, see gpustack/worker/serve_manager.py.
            arguments.extend(
                ["--data-parallel-rpc-port", str(self._model_instance.ports[1])]
            )
        return arguments

    def _build_mp_multinode_arguments(
        self,
        ctx: _VLLMArgsContext,
    ) -> List[str]:
        """
        MP multi-node (non-Ray) path. Dispatches to one of three parameter
        shapes based on the resolved topology:

        - ``dp_only``  → ``--data-parallel-*`` only; vLLM treats every node as
          a DP engine head (no PP/TP spans nodes). Only followers carry
          ``--data-parallel-start-rank``; on the leader it would select hybrid
          LB instead of internal LB.
        - ``mp_only``  → ``--nnodes`` + ``--node-rank`` only; a single DP rank
          is spread across all nodes for cross-node TP/PP.
        - ``nested``   → both sets; vLLM derives node role internally via
          ``node_rank % nnodes_within_dp``.

        Followers also carry ``--headless`` to skip the API server. The leader
        always exposes the HTTP API (handled by --host/--port elsewhere).
        Exception: under ``--data-parallel-hybrid-lb`` every DP engine serves
        its own API, so ``--headless`` is not injected.
        """
        if (
            (
                get_model_instance_workloads(self._model_instance) is not None
                and vllm_lb_mode(self._model.backend_parameters)
                == "multi_port_external"
            )
            or not ctx.is_distributed
            or ctx.executor_backend != "mp"
            or ctx.topology is None
        ):
            return []

        topology = ctx.topology
        leader_ip = self._model_instance.worker_ip
        arguments: List[str] = []
        if self._declared_executor(ctx) is None:
            arguments.extend(["--distributed-executor-backend", "mp"])

        # serve_manager._assign_ports reserves ports[1] for the DP RPC
        # endpoint (ZMQ) and ports[2] for the PyTorch master endpoint
        # (TCPStore). The two channels use different protocols and can't
        # share one port, so each shape consumes the subset it needs.
        dp_rpc_port = str(self._model_instance.ports[1])
        master_port = str(self._model_instance.ports[2])
        if topology.shape == "dp_only":
            # Since vLLM 0.28, --data-parallel-start-rank on the leader reads as
            # an opt-in to hybrid LB, which then rejects the headless followers.
            # The leader's DP rank is implicitly 0, so only followers send it.
            if topology.start_rank > 0:
                extend_args_no_exist(
                    arguments,
                    ("--data-parallel-start-rank", str(topology.start_rank)),
                )
            extend_args_no_exist(
                arguments,
                ("--data-parallel-address", leader_ip),
                ("--data-parallel-rpc-port", dp_rpc_port),
            )
        elif topology.shape == "mp_only":
            extend_args_no_exist(
                arguments,
                ("--nnodes", str(topology.nnodes)),
                ("--node-rank", str(topology.node_rank)),
                ("--master-addr", leader_ip),
                ("--master-port", master_port),
            )
        else:  # nested
            extend_args_no_exist(
                arguments,
                ("--nnodes", str(topology.nnodes)),
                ("--node-rank", str(topology.node_rank)),
                ("--master-addr", leader_ip),
                ("--master-port", master_port),
                ("--data-parallel-address", leader_ip),
                ("--data-parallel-rpc-port", dp_rpc_port),
            )

        # Hybrid-LB requires every DP engine (leader and followers alike) to
        # run its own API server, so skip the headless injection when the user
        # opts into it.
        hybrid_lb = find_bool_parameter(
            self._distributed_parameters(ctx),
            VLLM_HYBRID_LB_ALIASES,
            negative_param_names=VLLM_HYBRID_LB_NEGATIVE_ALIASES,
            last_wins=True,
            tokenized=True,
        )
        if topology.is_follower and not hybrid_lb:
            extend_args_no_exist(arguments, "--headless")
        return arguments

    def _build_extended_kv_cache_arguments(self, ctx: _VLLMArgsContext) -> List[str]:
        extended = self._model.extended_kv_cache
        if not (extended and extended.enabled):
            return []

        if extended.is_shared():
            # Shared mode: accelerator support is the provider catalog's
            # call — the server-side resolver picks the integration by the
            # worker's framework and snapshots the outcome, so the worker
            # applies the snapshot verbatim. Without an injected snapshot
            # the instance starts degraded (no shared cache), so no
            # connector args apply.
            cache_config = self._model_instance.cache_config
            if cache_config and cache_config.injected:
                return list(cache_config.args or [])
            return []

        vendor, _, arch_family = self._get_device_info()
        extra_arguments: List[str] = []
        if ctx:
            entrypoint = getattr(ctx, "entrypoint", None)
            if entrypoint:
                extra_arguments.extend(entrypoint)
            generated_arguments = getattr(ctx, "generated_arguments", None)
            if generated_arguments:
                extra_arguments.extend(generated_arguments)
        return self._build_local_kv_cache_arguments(
            vendor,
            arch_family,
            extra_arguments=extra_arguments,
            user_arguments=getattr(ctx, "user_arguments", None),
        )

    def _log_local_kv_cache_pd_advisory(
        self, version: Optional[str], reason: str
    ) -> None:
        from packaging.version import InvalidVersion, Version

        try:
            parsed = Version(version)
        except InvalidVersion:
            parsed = None
        if parsed and not (
            parsed.local or parsed.is_prerelease or self._model.image_name
        ):
            logger.warning(
                "%s PD engine-version ranges are advisory; "
                "attempting requested KV cache offload configuration.",
                reason,
            )
        else:
            logger.info(
                "PD KV cache offload compatibility is unverified for the custom "
                "image or non-release build. Built-in version check: %s "
                "Attempting requested KV cache offload configuration.",
                reason,
            )

    def _build_local_kv_cache_arguments(
        self,
        vendor: Optional[str],
        arch_family: Optional[str],
        *,
        extra_arguments: Optional[List[str]] = None,
        user_arguments: Optional[List[str]] = None,
    ) -> List[str]:
        """Wire local CPU offload using the selected engine's cache layout."""
        version = get_engine_version(self._model)
        disaggregation = getattr(self._model, "disaggregation", None)
        if user_arguments is None:
            user_arguments = normalize_vllm_parameters(
                getattr(self._model, "backend_parameters", None)
            )
        argv = normalize_vllm_parameters(
            [*(extra_arguments or []), *user_arguments], tokenized=True
        )
        prefix_caching_disabled = is_vllm_prefix_caching_disabled(None, argv)
        validation = EngineValidation.for_launch(self._model_instance)
        reason = vllm_local_kv_cache_unsupported_reason(
            vendor,
            arch_family,
            version,
            prefix_caching_disabled=prefix_caching_disabled,
            validation=validation,
        )
        for message in validation.warnings:
            logger.warning(
                "Instance %s: %s", getattr(self._model_instance, "name", None), message
            )
        if reason:
            if not disaggregation or vllm_local_kv_cache_unsupported_reason(
                vendor,
                arch_family,
                version,
                prefix_caching_disabled=prefix_caching_disabled,
                advisory_version_floor=True,
            ):
                logger.warning(f"{reason} Skipping KV cache offload configuration.")
                return []
            self._log_local_kv_cache_pd_advisory(version, reason)

        if not uses_vllm_native_cpu_offload(vendor, version):
            return [
                "--kv-transfer-config",
                '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}',
            ]

        ascend_offloading = uses_ascend_offloading_connector(vendor, version)
        supports_pp = supports_vllm_pipeline_offload(vendor, version)
        if ascend_offloading or not supports_pp:
            pp, world_size, shared_budget = self._local_kv_cache_topology(argv)
            if pp != 1 and not supports_pp:
                logger.warning(
                    "Skipping automatic KV cache offload because %s. "
                    "CPU block counts may differ across pipeline stages. "
                    "Set --pipeline-parallel-size=1 or configure --kv-transfer-config "
                    "explicitly if the engine aligns them.",
                    (
                        "--config may enable pipeline parallelism"
                        if pp is None
                        else "pipeline parallelism is enabled"
                    ),
                )
                return []

        if version is None and self._uses_backend_family():
            logger.info(
                "vLLM local KV cache engine version is unknown for backend %s; "
                "attempting the requested connector configuration.",
                self._model.backend,
            )

        if ascend_offloading:
            connector = "OffloadingConnector"
            capacity = self._ascend_offloading_capacity(world_size, shared_budget)
            if capacity <= 0:
                logger.warning(
                    "OffloadingConnector requires a positive CPU cache budget. "
                    "Set a local cache RAM size or ratio. Skipping KV cache offload."
                )
                return []
            # Retain generated tokens for reuse in subsequent conversation turns.
            extra_config = {"cpu_bytes_to_use": capacity, "offload_prompt_only": False}
        else:
            connector = "SimpleCPUOffloadConnector"
            extra_config = {}
            ram_bytes = self._resolve_local_kv_cache_bytes()
            if ram_bytes:
                ranks = self._resolve_local_kv_cache_ranks()
                extra_config["cpu_bytes_to_use_per_rank"] = ram_bytes // ranks

        extended = self._model.extended_kv_cache
        if extended.chunk_size and extended.chunk_size > 0:
            # Use the engine's block boundaries, including hybrid KV groups
            # whose block sizes can differ within a single model.
            logger.warning(
                "Cache chunk size does not apply to local extended KV cache "
                "with vLLM. Ignoring it."
            )

        return [
            "--kv-transfer-config",
            json.dumps(
                {
                    "kv_connector": connector,
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": extra_config,
                },
                separators=(",", ":"),
            ),
        ]

    def _local_kv_cache_topology(
        self, argv: List[str]
    ) -> Tuple[Optional[int], int, bool]:
        """Return final PP, ranks per engine and whether the budget spans workers."""
        instance = self._model_instance
        servers = getattr(instance, "distributed_servers", None)
        if servers and get_model_instance_workloads(instance) is not None:
            # Managed launchers replace command-line TP and PP with the allocation.
            counts = [
                (
                    self._resolve_local_kv_cache_ranks()
                    if member.worker_id == self._worker.id
                    else len(member.gpu_indexes or [])
                )
                for member in [instance, *(servers.subordinate_workers or [])]
            ]
            topology = managed_lb_parallelism(self._model.backend_parameters, counts)
            return (
                topology.pp,
                sum(counts) // topology.dp,
                topology.nnodes_within_dp > 1,
            )

        parallel = parse_user_parallelism(argv, last_wins=True, tokenized=True)
        # CLI options take precedence over YAML, which only the engine can read.
        pp = parallel.pp
        if pp is None and find_parameter(argv, ["config"], tokenized=True) is None:
            pp = 1
        world_size = (parallel.tp or 1) * (pp or 1) * (parallel.pcp or 1)
        if not servers or not servers.subordinate_workers:
            return pp, world_size, False
        dp_backend = find_last_parameter(
            argv, ["data-parallel-backend", "dpb"], tokenized=True
        )
        shared_budget = (
            world_size > self._resolve_local_kv_cache_ranks()
            or self._executor_backend(argv) == "ray"
            or dp_backend == "ray"
        )
        return pp, world_size, shared_budget

    def _ascend_offloading_capacity(self, world_size: int, shared_budget: bool) -> int:
        """Compute the total CPU tier budget for one vLLM engine."""
        local_ranks = self._resolve_local_kv_cache_ranks()
        per_rank = (self._resolve_local_kv_cache_bytes() or 0) // local_ranks
        if not shared_budget:
            return per_rank * world_size

        instance = self._model_instance
        servers = instance.distributed_servers
        # One configuration must fit every worker that receives it, even
        # when each Ray DP replica fits entirely on a single worker.
        for member in [instance, *(servers.subordinate_workers or [])]:
            claim = member.computed_resource_claim
            vram = (claim.vram if claim else None) or {}
            ranks = len(getattr(member, "gpu_indexes", None) or vram) or 1
            budget = self._resolve_local_kv_cache_bytes(vram_bytes=sum(vram.values()))
            per_rank = min(per_rank, (budget or 0) // ranks)
        return per_rank * world_size

    def _build_ascend_310p_arguments(self, ctx: _VLLMArgsContext) -> List[str]:
        if not is_ascend_310p(self._get_selected_gpu_devices()):
            return []
        return ["--enforce-eager", "--dtype", "float16"]

    def _build_ray_configuration(
        self,
        is_leader: bool,
    ) -> (List[str], List[str], Optional[List[ContainerPort]]):
        # Parse the Ray port range from configuration,
        # assign ports in order as below:
        # 1.  GCS server port (the first port of the range)
        # 2.  Client port (reserved for compatibility, not used anymore, see https://github.com/gpustack/gpustack/issues/4171)
        # 3.  Dashboard port
        # 4.  Dashboard gRPC port (no longer used, since Ray 2.45.0 kept for backward compatibility)
        # 5.  Dashboard agent gRPC port
        # 6.  Dashboard agent listen port
        # 7.  Metrics export port
        # 8.  Node Manager port
        # 9.  Object Manager port
        # 10. Raylet runtime env agent port
        # 11. Minimum port number for the worker
        # 12. Maximum port number for the worker (the last port of the range)

        start, end = network.parse_port_range(self._config.ray_port_range)
        gcs_server_port = start
        # client_port = start + 1
        dashboard_port = start + 2
        dashboard_grpc_port = start + 3
        dashboard_agent_grpc_port = start + 4
        dashboard_agent_listen_port = start + 5
        metrics_export_port = start + 6
        node_manager_port = start + 7
        object_manager_port = start + 8
        raylet_runtime_env_agent_port = start + 9
        worker_port_min = start + 10
        worker_port_max = end

        command = [
            "ray",
            "start",
        ]
        arguments = [
            "--block",
            "--disable-usage-stats",
            "--verbose",
            f"--node-manager-port={node_manager_port}",
            f"--object-manager-port={object_manager_port}",
            f"--runtime-env-agent-port={raylet_runtime_env_agent_port}",
            f"--dashboard-agent-grpc-port={dashboard_agent_grpc_port}",
            f"--dashboard-agent-listen-port={dashboard_agent_listen_port}",
            f"--metrics-export-port={metrics_export_port}",
            f"--min-worker-port={worker_port_min}",
            f"--max-worker-port={worker_port_max}",
            f"--node-ip-address={self._worker.ip}",
        ]
        devices = self._get_selected_gpu_devices()
        if devices and all(device.type in _RAY_GPU_DEVICE_TYPES for device in devices):
            # Ray registers one accelerator type per node, the first its
            # detectors report in no fixed order. Another device, such as the
            # /dev/accel node of an NPU that Ray takes for a TPU, could win,
            # and the GPUs the placement group asks for would not be there.
            arguments.append(f"--num-gpus={len(devices)}")
        ports = [
            ContainerPort(
                internal=port,
            )
            for port in [
                dashboard_grpc_port,
                dashboard_agent_grpc_port,
                dashboard_agent_listen_port,
                metrics_export_port,
                node_manager_port,
                object_manager_port,
                raylet_runtime_env_agent_port,
            ]
        ]

        if is_leader:
            arguments.extend(
                [
                    "--head",
                    f"--port={gcs_server_port}",
                    f"--dashboard-host={self._worker.ip}",
                    f"--dashboard-port={dashboard_port}",
                ]
            )
            ports.extend(
                [
                    ContainerPort(
                        internal=port,
                    )
                    for port in [gcs_server_port, dashboard_port]
                ]
            )
        else:
            arguments.extend(
                [
                    f"--address={self._model_instance.worker_ip}:{gcs_server_port}",
                ]
            )

        return command, arguments, ports


@dataclass
class MultinodeTopology:
    """Resolved multi-node deployment topology from one node's perspective.

    Fields:
      - ``shape``: which set of vLLM arguments to emit (see
        :py:meth:`VLLMServer._build_mp_multinode_arguments`).
      - ``tp`` / ``pp``: cluster-wide, identical on every node.
      - ``dp``: total DP rank count across the whole cluster.
      - ``dpl``: ``--data-parallel-size-local`` value to emit on this node.
        In ``dp_only`` shape this may differ per node (heterogeneous clusters);
        in ``mp_only`` / ``nested`` it is always 1.
      - ``nnodes`` / ``node_rank``: physical cluster size and this node's
        position in it (0 = leader).
      - ``start_rank``: ``--data-parallel-start-rank`` to emit in ``dp_only``.
        In other shapes vLLM derives DP rank internally from
        ``node_rank % nnodes_within_dp``; we still surface the implied value
        for diagnostics.
      - ``is_follower``: whether this node should carry ``--headless``.
    """

    shape: MultinodeShape
    tp: int
    pp: int
    dp: int
    dpl: int
    nnodes: int
    node_rank: int
    start_rank: int
    is_follower: bool


def cal_multinode_topology(
    model_instance: ModelInstance,
    deployment_metadata: ModelInstanceDeploymentMetadata,
    user: Optional[MultinodeUserParallelism] = None,
) -> MultinodeTopology:
    """Translate user-supplied parallelism hints + physical topology into the
    vLLM parameter shape this node should emit.

    Delegates cluster-level validation and shape inference to
    :func:`validate_multinode_topology`, then layers on the node-perspective
    fields (``my_idx`` / ``start_rank`` / ``is_follower``).
    """
    g_main = len(model_instance.gpu_indexes) if model_instance.gpu_indexes else 1
    subordinate = (
        model_instance.distributed_servers.subordinate_workers
        if model_instance.distributed_servers
        and model_instance.distributed_servers.subordinate_workers
        else []
    )
    gpu_per_node = [g_main] + [len(s.gpu_indexes or []) for s in subordinate]
    nnodes = len(gpu_per_node)

    # This node's physical rank.
    if deployment_metadata.distributed_follower:
        my_idx = (deployment_metadata.distributed_follower_index or 0) + 1
        is_follower = True
    else:
        my_idx = 0
        is_follower = False
    if my_idx >= nnodes:
        raise ValueError(
            f"vLLM multi-node: follower index {my_idx} out of bounds "
            f"(cluster has {nnodes} workers)."
        )

    validated = validate_multinode_topology(gpu_per_node, user)

    if validated.shape == "dp_only":
        start_rank = sum(validated.dpl_per_node[:my_idx])
    else:
        # mp_only / nested: vLLM derives DP rank from node_rank // nnodes_within_dp.
        start_rank = my_idx // validated.nnodes_within_dp

    return MultinodeTopology(
        shape=validated.shape,
        tp=validated.tp,
        pp=validated.pp,
        dp=validated.dp,
        dpl=validated.dpl_per_node[my_idx],
        nnodes=nnodes,
        node_rank=my_idx,
        start_rank=start_rank,
        is_follower=is_follower,
    )


def get_auto_parallelism_arguments(
    backend_parameters: List[str],
    model_instance: ModelInstance,
    is_distributed: bool,
    deployment_metadata: Optional[ModelInstanceDeploymentMetadata] = None,
    backend_version: Optional[str] = None,
    image_name: Optional[str] = None,
    *,
    legacy_launch: bool = False,
    executor_backend: Optional[ExecutorBackend] = None,
    tokenized: bool = False,
) -> List[str]:
    if (
        not legacy_launch
        and vllm_lb_mode(backend_parameters, tokenized=tokenized)
        == "multi_port_external"
    ):
        return []
    if (
        is_distributed
        and deployment_metadata is not None
        and (
            executor_backend
            or resolve_executor_backend(
                backend_parameters, backend_version, image_name, tokenized=tokenized
            )
        )
        == "mp"
    ):
        # MP multi-node: derive shape-specific defaults for tp/pp/dp/dpl
        # so the cluster works out-of-the-box; subordinate workers receive
        # the same backend_parameters, so any non-None field acts as a hard
        # cluster-wide constraint.
        user = parse_user_parallelism(
            backend_parameters, last_wins=True, tokenized=tokenized
        )
        topology = cal_multinode_topology(model_instance, deployment_metadata, user)
        derived: List[str] = []
        if user.tp is None:
            derived.extend(["--tensor-parallel-size", str(topology.tp)])
        if user.pp is None and topology.pp > 1:
            derived.extend(["--pipeline-parallel-size", str(topology.pp)])
        # dp/dpl are only meaningful when the shape actually emits them
        # (dp_only and nested). mp_only operates with dp=1, dpl=1 implicit.
        if topology.shape in ("dp_only", "nested"):
            if user.dp is None:
                derived.extend(["--data-parallel-size", str(topology.dp)])
            if user.dpl is None:
                derived.extend(["--data-parallel-size-local", str(topology.dpl)])
        return derived

    parallelism = find_parameter(
        normalize_vllm_parameters(backend_parameters, tokenized=tokenized),
        [
            "tensor-parallel-size",
            "tp",
            "pipeline-parallel-size",
            "pp",
            "data-parallel-size",
            "dp",
        ],
        tokenized=True,
    )

    if parallelism is not None:
        return []

    if is_distributed:
        # distributed across multiple workers (Ray sidecar path)
        tp, pp = cal_distributed_parallelism_arguments(model_instance)
        return [
            "--tensor-parallel-size",
            str(tp),
            "--pipeline-parallel-size",
            str(pp),
        ]

    if model_instance.gpu_indexes is not None and len(model_instance.gpu_indexes) > 1:
        # single worker with multiple GPUs
        return [
            "--tensor-parallel-size",
            str(len(model_instance.gpu_indexes)),
        ]

    return []


def get_access_log_arguments(
    backend_parameters: List[str], backend_version: Optional[str] = None
) -> List[str]:
    """
    Get default vLLM access log filter arguments.
    --disable-access-log-for-endpoints was introduced in vLLM 0.16.0.
    """
    if not backend_version_in_range(backend_version, ">=0.16.0"):
        return []

    access_log_filter = find_parameter(
        backend_parameters,
        ["disable-access-log-for-endpoints"],
    )
    if access_log_filter is not None:
        return []

    return ["--disable-access-log-for-endpoints", "/metrics"]


def get_cache_report_arguments(
    backend_parameters: List[str], backend_version: Optional[str] = None
) -> List[str]:
    """
    Auto-inject `--enable-prompt-tokens-details` so vLLM populates
    `usage.prompt_tokens_details.cached_tokens` in OpenAI responses.

    Only injected for vLLM >= v0.9.0.1 — earlier V1 builds silently dropped
    the field (https://github.com/vllm-project/vllm/pull/18149).

    Prefix caching itself is the user's responsibility (`--enable-prefix-caching`):
    V1 has it on by default, V0 does not.
    """
    if not backend_version_in_range(backend_version, ">=0.9.0.1"):
        return []
    if find_bool_parameter(
        backend_parameters,
        ["enable-prompt-tokens-details", "no-enable-prompt-tokens-details"],
    ):
        return []
    return ["--enable-prompt-tokens-details"]
