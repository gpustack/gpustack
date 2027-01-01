import json
import logging
import os
from typing import Dict, List, Optional, Tuple

from gpustack_runtime.detector import ManufacturerEnum
from packaging.version import InvalidVersion, Version
from packaging.specifiers import SpecifierSet

from gpustack_runtime.deployer import (
    Container,
    ContainerPort,
    ContainerResources,
    ContainerEnv,
    ContainerExecution,
    ContainerProfileEnum,
    WorkloadPlan,
    create_workload,
    ContainerRestartPolicyEnum,
)

from gpustack.logging import log_export_configured
from gpustack.observability.tracing import (
    allows_managed_engine_tracing,
    set_engine_trace_instance,
    set_engine_trace_service_name,
)
from gpustack.scheduler.model_registry import is_multimodal_model
from gpustack.schemas.models import (
    get_engine_version,
    LoraListEntry,
    ModelInstance,
    ModelInstanceComponent,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    ROUTER_DEFAULT_CPU,
    ROUTER_DEFAULT_MEMORY,
    SGLANG_NATIVE_ROUTER_VERSION,
    is_frozen_pd_role,
    is_image_or_video_model,
    ModelInstanceDeploymentMetadata,
)
from gpustack.utils.command import (
    SGLANG_WEIGHT_OPTIONS,
    SGLangPDLaunch,
    backend_version_in_range,
    find_bool_parameter,
    find_last_parameter,
    find_parameter,
    extend_args_no_exist,
    engine_version_schedules_by_priority,
    extend_sglang_priority_scheduling_arguments,
    has_sglang_diffusion_parallelism,
    request_priority_injection_enabled,
    sglang_command_parallelism,
    sglang_run_command_args,
)
from gpustack.utils.envs import sanitize_env
from gpustack.utils.inference_backend import versioned_run_command
from gpustack.utils.runtime import set_container_rdma
from gpustack.utils.sglang_port_layout import (
    SGLANG_SMG_METRICS_BAND,
    SGLangPortBindings,
    SGLangPortLayout,
    cp_uses_attention_tcp,
    sglang_pd_launch,
    sglang_port_layout_for_instance,
    uses_sglang_rust_server,
)
from gpustack.utils.version import version_in_range
from gpustack.utils.model_config import get_hf_text_config
from gpustack.worker.compile_cache import SGLANG_CACHE_SUBDIRECTORY
from gpustack.worker.engine_sleep import has_host_memory_for, weights_size
from gpustack.utils.engine_sleep import (
    SGLANG_ENABLE_SLEEP,
    SGLANG_KEEP_WEIGHTS,
    has_comparable_answers,
    reads_weights_twice,
    sglang_requires_sleep_admin_key,
    sglang_sleep_keys,
    sleeps_in_pool,
)
from gpustack.worker.backends.base import (
    InferenceServer,
    cal_distributed_parallelism_arguments,
    is_ascend,
    read_lora_max_rank,
)

from gpustack.validation.scheduler import EngineValidation
from gpustack.worker.tokenizer_assets import (
    SGLANG_TOKENIZER_DIR,
    read_sglang_tokenizer_source,
)
from gpustack.utils.model_instance_workers import (
    SGLangRouting,
    explicit_sglang_runner,
    sglang_algorithm_name,
    get_model_instance_workloads,
    is_native_sglang_version,
    parse_sglang_routing,
    sglang_smg_mode,
    sglang_runner_for_image,
    uses_native_sglang_router,
    validate_sglang_dpa_version,
    validate_sglang_diffusion_version,
    validate_sglang_routing_engine,
)


def normalize_sglang_smg_router_version(
    router_version: Optional[str],
    *,
    package: Optional[str] = None,
) -> Optional[str]:
    """Check package metadata or a resolved Engine component's Router version."""
    if package is None:
        if router_version in (None, SGLANG_NATIVE_ROUTER_VERSION):
            return router_version
        package = "sglang-router"
    expected = SGLANG_NATIVE_ROUTER_VERSION if package == "sgl-router" else "0.3.2"
    public: Optional[str] = None
    if isinstance(router_version, str):
        try:
            public = Version(router_version).public
        except InvalidVersion:
            public = None
    if public != expected:
        raise ValueError(
            f"SGLang SMG requires {package} {expected}, but the selected image "
            f"declares {router_version!r}"
        )
    return public


def resolve_sglang_smg_router_version(
    dependencies: Optional[Dict[str, str]],
    *,
    native_if_unprobed: bool = False,
) -> Optional[str]:
    """Prefer measured dependencies and use the Runner version only when unprobed."""
    if dependencies is None:
        return SGLANG_NATIVE_ROUTER_VERSION if native_if_unprobed else None
    if is_native_sglang_version(dependencies.get("sglang")):
        # The native binary is bundled by the SGLang image and may not have
        # Python package metadata. Honor a measured version when available.
        return normalize_sglang_smg_router_version(
            dependencies.get("sgl-router", SGLANG_NATIVE_ROUTER_VERSION),
            package="sgl-router",
        )
    if "sglang-router" not in dependencies or dependencies["sglang-router"] is None:
        raise ValueError(
            "SGLang SMG requires sglang-router 0.3.2, but the selected image "
            "metadata does not include sglang-router"
        )
    return normalize_sglang_smg_router_version(
        dependencies["sglang-router"], package="sglang-router"
    )


def split_sglang_smg_parameters(
    parameters: Optional[List[str]],
    router_version: Optional[str],
    *,
    tokenized: bool = False,
) -> Tuple[List[str], SGLangRouting]:
    """Split policy flags for the supported SMG command and reject known mismatches."""
    version = normalize_sglang_smg_router_version(router_version)
    return parse_sglang_routing(
        parameters, tokenized=tokenized, native=version == SGLANG_NATIVE_ROUTER_VERSION
    )


def _native_router_arguments(routing: SGLangRouting) -> List[str]:
    args = []
    if routing.needs_tokenizer:
        # Tokenize for routing, but leave the Engine in charge of rendering
        # the original messages and applying its own template defaults.
        args.extend(
            [
                "--tokenizer-path",
                f"{SGLANG_TOKENIZER_DIR}/tokenizer.json",
                "--disable-input-ids-forwarding",
            ]
        )
    else:
        args.append("--no-tokenizer")
    for option, value in (
        ("--chat-routing", routing.chat_routing),
        ("--policy", routing.policy),
        ("--session-id-header", routing.session_id_header),
        ("--dp-rank-policy", routing.rank_policy),
    ):
        if value is not None:
            args.extend((option, value))
    return args


def build_sglang_smg_workload(
    name: str,
    image: str,
    routing: SGLangRouting,
    component: ModelInstanceComponent,
    worker_ip: str,
    engine_url: str,
    *,
    router_version: Optional[str] = None,
    model_name: Optional[str] = None,
) -> WorkloadPlan:
    """Build a CPU SMG plan without preparing Engine files, devices or commands."""
    args = [
        "--host",
        worker_ip,
        "--port",
        str(component.api_port),
        "--worker-urls",
        engine_url,
        "--dp-aware",
    ]
    ports = [ContainerPort(internal=component.api_port)]
    if router_version == SGLANG_NATIVE_ROUTER_VERSION:
        if not model_name or component.metrics_port is not None:
            raise ValueError(
                "Native sgl-router requires a model name and shared metrics"
            )
        command = ["sgl-router"]
        args.extend([f"--model-id={model_name}", *_native_router_arguments(routing)])
    else:
        if component.metrics_port is None:
            raise ValueError("sglang-router requires a separate metrics port")
        command = ["python3", "-m", "sglang_router.launch_router"]
        args.extend(
            [
                "--policy",
                routing.policy,
                "--prometheus-host",
                worker_ip,
                "--prometheus-port",
                str(component.metrics_port),
            ]
        )
        ports.append(ContainerPort(internal=component.metrics_port))
    resources = ContainerResources()
    resources["cpu"], resources["memory"] = (
        ROUTER_DEFAULT_CPU,
        ROUTER_DEFAULT_MEMORY,
    )
    return WorkloadPlan(
        name=name,
        host_network=True,
        host_ipc=False,
        containers=[
            Container(
                name="default",
                image=image,
                profile=ContainerProfileEnum.RUN,
                restart_policy=ContainerRestartPolicyEnum.NEVER,
                execution=ContainerExecution(command=command, args=args),
                envs=[
                    ContainerEnv(name="TORCH_DEVICE_BACKEND_AUTOLOAD", value="0"),
                    ContainerEnv(name="ASCEND_VISIBLE_DEVICES", value="void"),
                    ContainerEnv(name="NVIDIA_VISIBLE_DEVICES", value="void"),
                ],
                resources=resources,
                ports=ports,
            )
        ],
    )


logger = logging.getLogger(__name__)


def extend_sglang_mounted_lora_arguments(
    arguments: List[str],
    mounted_loras: Optional[List[LoraListEntry]],
    backend_parameters: Optional[List[str]],
) -> None:
    """Inject SGLang --lora-paths flags. Skipped when caller already set them.

    m.lora_name is the fully-qualified "<base>:<lora>" id used everywhere else
    in GPUStack, but sglang's OpenAI handler splits model="<base>:<lora>" on
    ":" and matches the right-hand side against registered names — so the
    --lora-paths entry must be registered under the bare "<lora>" suffix.
    """
    if not mounted_loras:
        return
    if find_parameter(backend_parameters or [], ["lora-paths", "lora_paths"]):
        return
    if find_parameter(arguments, ["lora-paths", "lora_paths"], tokenized=True):
        return

    modules: List[Tuple[str, str]] = []
    for m in mounted_loras:
        if not m.lora_name or not m.path:
            continue
        adapter_name = (
            m.lora_name.rsplit(":", 1)[1] if ":" in m.lora_name else m.lora_name
        )
        modules.append((adapter_name, m.path))
    if not modules:
        return

    extend_args_no_exist(arguments, "--enable-lora")
    arguments.append("--lora-paths")
    for name, path in modules:
        # An entry is '<name>=<path>', so a name holding '=' would be cut
        # short. The JSON form carries it whole, and SGLang has read it that
        # way since 0.5.1, the oldest runner shipped here. Every other name
        # keeps the plain form.
        if "=" in name:
            arguments.append(json.dumps({"lora_name": name, "lora_path": path}))
        else:
            arguments.append(f"{name}={path}")
    extend_args_no_exist(
        arguments,
        ("--max-loras-per-batch", str(max(len(modules) + 1, 2))),
    )

    if not find_parameter(backend_parameters or [], ["max-lora-rank", "max_lora_rank"]):
        max_rank = read_lora_max_rank([path for _, path in modules])
        if max_rank:
            extend_args_no_exist(arguments, ("--max-lora-rank", str(max_rank)))


class SGLangServer(InferenceServer):
    """
    Containerized SGLang inference server backend using gpustack-runtime.

    This backend runs SGLang in a Docker container managed by gpustack-runtime,
    providing better isolation, resource management, and deployment consistency.
    """

    is_diffusion = False
    _smg_router_version: Optional[str] = None

    def start(self):
        try:
            if is_image_or_video_model(self._model):
                self.is_diffusion = True
            self._start()
        except Exception as e:
            self._handle_error(e)

    def _handle_error(self, error: Exception):
        if get_model_instance_workloads(self._model_instance) is not None:
            try:
                current = self._clientset.model_instances.get(
                    id=self._model_instance.id, use_cache=False
                )
            except Exception:
                # The parent reconciles preparation failure from authority;
                # an uncertain child cannot invalidate a registered Engine.
                raise error
            engines = [
                w
                for w in get_model_instance_workloads(current, self._worker.id) or []
                if w.component is not None and w.component.kind == 'sglang_engine'
            ]
            if (
                (current.restart_count or 0)
                != (self._model_instance.restart_count or 0)
                or current.draining_since is not None
                or engines
            ):
                logger.warning(
                    'Component preparation ended after Engine handoff: %s', error
                )
                raise error
        return super()._handle_error(error)

    def _start(self):
        kind = "Diffusion " if self.is_diffusion else ""
        logger.info(
            f"Starting SGLang {kind}model instance: {self._model_instance.name}"
        )

        managed = get_model_instance_workloads(self._model_instance) is not None
        if managed and not sglang_smg_mode(
            self._model,
            backend_family=self._backend_family,
            instance=self._model_instance,
        ):
            raise ValueError(
                "Managed components require ordinary multi-rank SGLang DP/DPA"
            )
        if not managed and self._model.disaggregation is None:
            _, routing = parse_sglang_routing(
                self._model.backend_parameters, native=None
            )
            if routing.requested:
                raise ValueError(
                    "--policy and --dp-rank-policy require a managed paired SMG component"
                )

        deployment_metadata = self._get_deployment_metadata()

        # Diffusion path does not support distributed deployment.
        env = self._get_configured_env(
            is_distributed=(not self.is_diffusion) and deployment_metadata.distributed,
        )

        # Resolve image first so that backend_version is populated before
        # building command args (version-gated arguments depend on it).
        image = self._get_configured_image()
        if not image:
            raise ValueError("Can't find compatible SGLang image")

        if managed:
            # A custom version can select a catalog Runner without an explicit
            # model image. Match the original reference before registry mapping.
            reference = getattr(self, "_resolved_image_reference", None)
            if (
                reference
                and not self._model.image_name
                and self._resolved_image_dependencies is None
                and not getattr(self, "_resolved_runner_image", False)
                and sglang_runner_for_image(reference)
            ):
                self._model = self._model.model_copy(update={"image_name": reference})
            dependencies = self._resolved_image_dependencies
            if dependencies is None and (
                runner := explicit_sglang_runner(
                    self._model, backend_family=self._backend_family
                )
            ):
                dependencies = runner.dependencies
            self._smg_router_version = resolve_sglang_smg_router_version(
                dependencies,
                native_if_unprobed=uses_native_sglang_router(
                    self._model, backend_family=self._backend_family
                ),
            )
            plan = self._model_instance.distributed_servers.sglang_routing_plan
            native = self._smg_router_version == SGLANG_NATIVE_ROUTER_VERSION
            if plan and plan.native_router not in (None, native):
                raise ValueError(
                    "The selected SGLang image no longer matches the allocated Router. "
                    "Use Restart Model to reallocate ports."
                )
            if dependencies is None:
                logger.warning(
                    "No dependency metadata for SGLang image %s; attempting "
                    "managed SMG startup assuming %s compatibility",
                    image,
                    (
                        f"sgl-router {SGLANG_NATIVE_ROUTER_VERSION}"
                        if self._smg_router_version == SGLANG_NATIVE_ROUTER_VERSION
                        else "sglang-router 0.3.2"
                    ),
                )
            _, routing = split_sglang_smg_parameters(
                self._model.backend_parameters, self._smg_router_version
            )
            if routing.needs_kv_events or routing.policy == "session_aware":
                self._validate_bundled_router(image, routing)

        command = self._get_configured_entrypoint(["sglang", "serve"])

        command_script = self._get_serving_command_script(env)

        # Build SGLang command arguments
        if self.is_diffusion:
            command_args, injected = self._build_command_args_for_diffusion(
                port=self._get_serving_port(),
                entrypoint=command,
            )
        else:
            command_args, injected = self._build_command_args(
                port=self._get_serving_port(),
                is_distributed=deployment_metadata.distributed,
                is_distributed_leader=deployment_metadata.distributed_leader,
                entrypoint=command,
                env=env,
            )

            # Check inferred TP and any launch template arguments in their
            # final override order without splitting argv again.
            validation = EngineValidation.for_launch(self._model_instance)
            validate_sglang_dpa_version(
                self._model,
                backend_family=self._backend_family,
                validation=validation,
                distributed=deployment_metadata.distributed,
                launch_args=[*(command or []), *command_args],
            )
            for message in validation.warnings:
                logger.warning("Instance %s: %s", self._model_instance.name, message)

        if managed and routing.needs_tokenizer:
            # Reject unusable files before handing the GPU workload to the
            # parent. Snapshot creation still rechecks the files after startup.
            read_sglang_tokenizer_source(self._model_path)
        self._record_injected_parameters(injected, env)

        self._create_workload(
            deployment_metadata=deployment_metadata,
            command=command,
            command_script=command_script,
            command_args=command_args,
            env=env,
            image=image,
        )

    def _validate_bundled_router(self, image: str, routing: SGLangRouting) -> None:
        # The standalone 0.1.0 distribution and the Runner's native binary
        # share a version number but do not support the same rank policies.
        reference = getattr(self, "_resolved_image_reference", None) or image
        runner = sglang_runner_for_image(reference)
        measured = (self._resolved_image_dependencies or {}).get("sglang")
        if (
            not runner
            or not is_native_sglang_version(runner.service_version)
            or (measured and Version(measured).public != runner.service_version)
        ):
            option = routing.policy or routing.rank_policy
            raise ValueError(
                f"SGLang routing with {option} requires a known SGLang 1.0+ "
                "Runner with a compatible bundled sgl-router."
            )

    def _create_workload(
        self,
        deployment_metadata: ModelInstanceDeploymentMetadata,
        command: Optional[List[str]],
        command_script: Optional[str],
        command_args: List[str],
        env: Dict[str, str],
        image: str,
    ):
        if self.is_diffusion:
            instance = getattr(self, "_model_instance", None)
            validation = EngineValidation.for_launch(instance)
            validate_sglang_diffusion_version(self._model, validation)
            for message in validation.warnings:
                logger.warning("Instance %s: %s", instance.name, message)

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
            ports=ports,
        )
        if self._should_enable_rdma(resources):
            set_container_rdma(run_container)

        host_ipc = self._host_ipc_enabled()
        shm_size = self._resolve_shm_size(
            container_config, resources, host_ipc=host_ipc
        )

        logger.info(f"Creating SGLang container workload: {deployment_metadata.name}")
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

        workload_plan = WorkloadPlan(
            name=deployment_metadata.name,
            host_network=True,
            host_ipc=host_ipc,
            shm_size=shm_size,
            containers=[run_container],
            run_as_user=container_config.user,
            run_as_group=container_config.group,
        )
        if get_model_instance_workloads(self._model_instance) is not None:
            self._prepare_component_workloads(workload_plan, image)
        else:
            transformed = self._transform_workload_plan(workload_plan)
            self._record_workload_env(workload_plan)
            create_workload(transformed)

        logger.info(f"Prepared SGLang container workload: {deployment_metadata.name}")

    def _prepare_component_workloads(
        self, engine_plan: WorkloadPlan, image: str
    ) -> None:
        """Return the complete local task set without creating runtime objects."""
        layout = self._port_layout()
        if not layout.components:
            raise ValueError(
                "Managed components require ordinary multi-rank SGLang DP/DPA"
            )
        callback = getattr(self, "_workload_plan_callback", None)
        if not callable(callback):
            raise ValueError("Managed SGLang requires the parent preparation channel")
        router_version = normalize_sglang_smg_router_version(self._smg_router_version)
        _, routing = split_sglang_smg_parameters(
            self._model.backend_parameters, router_version
        )
        mi, worker = self._model_instance, self._worker
        primary = mi.worker_id == worker.id
        bands = mi.named_ports or {}
        native = router_version == SGLANG_NATIVE_ROUTER_VERSION
        required = tuple(name for name, _, _ in layout.port_requests())
        if any(name not in bands for name in required):
            raise ValueError("SGLang component ports have not been reserved")
        container = engine_plan.containers[0]
        if mi.port != bands["_sglang_engine_api"].base or any(
            bands[name].base not in (mi.ports or []) for name in required
        ):
            raise ValueError(
                "SGLang component ports do not match the published allocation"
            )
        container.ports = [
            ContainerPort(internal=port)
            for port in self._port_bindings(primary).declared_ports
        ]
        manifests = [
            ModelInstanceWorkload(
                name=engine_plan.name,
                worker_id=worker.id,
                state=ModelInstanceWorkloadStateEnum.PENDING,
                component=ModelInstanceComponent(
                    kind="sglang_engine",
                    api_port=mi.port if primary else None,
                    dp_size=layout.ranks if primary else None,
                    image=image,
                    router_version=router_version,
                ),
            )
        ]
        plans = [self._transform_workload_plan(engine_plan)]
        self._record_workload_env(engine_plan)
        if primary:
            component = ModelInstanceComponent(
                kind="sglang_smg",
                api_port=bands["_sglang_smg_api"].base,
                metrics_port=None if native else bands[SGLANG_SMG_METRICS_BAND].base,
            )
            name = f"{mi.name}-r{mi.restart_count or 0}-smg-a0"
            smg = self._smg_workload_plan(name, image, routing, component)
            manifests.append(
                ModelInstanceWorkload(
                    name=name,
                    worker_id=worker.id,
                    state=ModelInstanceWorkloadStateEnum.PENDING,
                    component=component,
                )
            )
            plans.append(self._transform_workload_plan(smg, accelerator_free=True))
        callback(manifests, plans)

    def _smg_workload_plan(self, name, image, routing, component) -> WorkloadPlan:
        """Build an independent CPU-only router using the selected Engine image."""
        return build_sglang_smg_workload(
            name,
            image,
            routing,
            component,
            self._worker.ip,
            f"http://{self._model_instance.worker_ip}:{self._model_instance.port}",
            router_version=self._smg_router_version,
            model_name=self._model_instance.model_name,
        )

    def _get_configured_env(self, is_distributed: bool) -> Dict[str, str]:
        """
        Get environment variables for SGLang service.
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

        # Persist the compiled kernel caches so repeated starts don't recompile.
        # From v0.5.18 SGLang also redirects the Triton/Inductor/FlashInfer caches here.
        self._set_cache_env(env, "SGLANG_CACHE_DIR", SGLANG_CACHE_SUBDIRECTORY)

        # Apply distributed environment variables
        if is_distributed:
            self._set_distributed_env(env)

        # Apply Ascend-specific environment variables
        if is_ascend(self._get_selected_gpu_devices()):
            self._set_ascend_env(env)

        # Shared-cache connector env resolved server-side is snapshotted
        # onto the instance (e.g. the pinned hash seed keeping chunk keys
        # consistent across engine processes).
        extended_kv_cache = self._model.extended_kv_cache
        if (
            extended_kv_cache
            and extended_kv_cache.enabled
            and extended_kv_cache.is_shared()
        ):
            cache_config = getattr(self._model_instance, "cache_config", None)
            if cache_config and cache_config.injected:
                env.update(self._render_cache_injection_env(cache_config.env))

        return env

    def _uses_local_tp_template(self) -> bool:
        """Distinguish Worker-local TP from an equally sized literal TP."""
        command = self._model.run_command
        if not command and not is_frozen_pd_role(
            self._model, getattr(self._model_instance, "role", None)
        ):
            command, _ = versioned_run_command(
                self.inference_backend,
                self._model.backend_version,
                family_backend=self._uses_backend_family(),
            )
        if not command or "{{" not in command:
            return False
        variables = {**self._family_backend_env(), **(self._model.env or {})}
        # An env placeholder can supply the local TP value or the whole flag.
        tp = find_last_parameter(
            sglang_run_command_args(command, variables),
            ["tp", "tp-size", "tensor-parallel-size"],
            tokenized=True,
        )
        return tp == "{{gpu_count}}"

    def _build_command_args(
        self,
        port: int,
        is_distributed: bool,
        is_distributed_leader: bool,
        entrypoint: Optional[List[str]] = None,
        *,
        env: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[str], List[str]]:
        """
        Build SGLang command arguments for container execution.

        Returns:
            A tuple of (full_arguments, injected_backend_parameters) where
            injected_backend_parameters contains only the arguments automatically
            added by GPUStack, excluding the entrypoint and user-specified
            backend parameters.
        """
        default_arguments = [
            "--model-path",
            self._model_path,
        ]

        # Allow version-specific command override if configured (before appending extra args)
        arguments, uses_default_command = self.build_versioned_command_args(
            default_arguments
        )

        # Add auto parallelism arguments if needed
        auto_parallelism_arguments = get_auto_parallelism_arguments(
            self._model.backend_parameters,
            self._model_instance,
            is_distributed,
            launch_args=[*(entrypoint or []), *arguments],
            local_tp_template=(
                is_distributed
                and not uses_default_command
                and self._uses_local_tp_template()
            ),
        )
        arguments.extend(auto_parallelism_arguments)

        # Add metrics arguments if needed
        metrics_arguments = get_metrics_arguments(
            self._model.backend_parameters, self._model.env
        )
        arguments.extend(metrics_arguments)

        # Suppress high-frequency /metrics access logs by default.
        access_log_arguments = get_access_log_arguments(
            self._model.backend_parameters, get_engine_version(self._model)
        )
        arguments.extend(access_log_arguments)

        # Expose prefix-cache hits as cached_tokens in OpenAI usage.
        cache_report_arguments = get_cache_report_arguments(
            self._model.backend_parameters, get_engine_version(self._model)
        )
        arguments.extend(cache_report_arguments)

        # Add multimodal argument if needed
        if is_multimodal_model(self._get_model_architecture()):
            arguments.append("--enable-multimodal")

        # Add speculative config arguments if needed
        speculative_config_arguments = self._get_speculative_arguments()
        arguments.extend(speculative_config_arguments)

        user_backend_parameters = self._flatten_backend_param()
        port_bindings = self._port_bindings(
            is_distributed_leader,
            port,
            parameters=(
                [*(entrypoint or []), *arguments, *user_backend_parameters]
                if getattr(self._model_instance, "role", None)
                else None
            ),
        )
        arguments.extend(port_bindings.arguments)

        # Add hierarchical cache arguments if needed
        hicache_arguments = self._get_hicache_arguments()
        arguments.extend(hicache_arguments)

        extend_sglang_mounted_lora_arguments(
            arguments,
            self._model_instance.mounted_loras,
            self._model.backend_parameters,
        )

        # The deployment's request priority switch reaches the engine here:
        # priority scheduling on, unless the deployment set the flag itself.
        if request_priority_injection_enabled(self._model) and (
            # An engine from before the flag would not start with it.
            engine_version_schedules_by_priority(
                "sglang", get_engine_version(self._model)
            )
        ):
            extend_sglang_priority_scheduling_arguments(
                arguments, self._model.backend_parameters
            )

        # Add platform-specific parameters before user params so they appear in injected slice.
        if is_ascend(self._get_selected_gpu_devices()):
            # See https://github.com/sgl-project/sglang/pull/7722.
            arguments.extend(
                [
                    "--attention-backend",
                    "ascend",
                ]
            )
            if is_multimodal_model(self._get_model_architecture()):
                arguments.extend(
                    [
                        "--mm-attention-backend",
                        "ascend_attn",
                    ]
                )

        # Add user-defined backend parameters
        routing = None
        if get_model_instance_workloads(self._model_instance) is not None:
            user_backend_parameters, routing = split_sglang_smg_parameters(
                user_backend_parameters, self._smg_router_version, tokenized=True
            )
        # A command or entrypoint can already set the fraction used for placement.
        claim = self._model_instance.computed_resource_claim
        if (
            claim
            and (claim.vram_utilization or 0) > 0
            and find_last_parameter(
                [*(entrypoint or []), *arguments, *user_backend_parameters],
                ["mem-fraction-static"],
                tokenized=True,
            )
            is None
        ):
            arguments.extend(["--mem-fraction-static", str(claim.vram_utilization)])
        if (
            env is not None
            and entrypoint == ["sglang", "serve"]
            and uses_default_command
            and not self._model.run_command
        ):
            arguments.extend(
                self._get_observability_arguments(user_backend_parameters, env)
            )
            arguments.extend(
                self._get_sleep_arguments(env, [*arguments, *user_backend_parameters])
            )
        arguments.extend(user_backend_parameters)

        # Match the served model name to the deployment name used in API requests.
        extend_args_no_exist(
            arguments,
            ("--host", self._worker.ip),
            ("--port", str(port)),
        )
        if not any(arg.partition("=")[0] == "--served-model-name" for arg in arguments):
            name = self._model_instance.model_name
            # A deployment without an automatic route can have a flag-like name.
            if name.startswith("-"):
                arguments.append(f"--served-model-name={name}")
            else:
                arguments.extend(["--served-model-name", name])

        launch_args = [*(entrypoint or []), *arguments]
        layout = self._port_layout(launch_args)
        if routing is not None:
            validate_sglang_routing_engine(
                routing, launch_args, model_path=self._model_path
            )
            arguments.extend(layout.publisher_arguments(self._model_instance))
        layout.validate_runtime_port_demand(
            self._model_instance, [*(entrypoint or []), *arguments]
        )
        if port_bindings.enforce_parameters:
            port_bindings.validate_parameters(arguments)

        injected = self._get_injected_backend_parameters(
            arguments, user_backend_parameters, entrypoint
        )

        return arguments, injected

    def _get_sleep_arguments(
        self, env: Dict[str, str], launch_args: Optional[List[str]] = None
    ) -> List[str]:
        """Start the engine so that it can sleep, where the deployment wants that.

        It also has to be told now whether its weights will go to host memory.
        Where the deployment leaves that open they do, if they fit there today.
        """
        if not self._enable_native_sleep():
            return []
        model, instance = self._model, self._model_instance
        tokenized = launch_args is not None
        args = launch_args if tokenized else model.backend_parameters or []
        version = get_engine_version(model)
        _, admin = sglang_sleep_keys(args, env, version, tokenized=tokenized)
        if sglang_requires_sleep_admin_key(version) and not admin:
            self._native_sleep_enabled = False
            logger.warning(
                "Model instance %s cannot use SGLang Sleep without an administrator key",
                instance.name,
            )
            return []
        if sleeps_in_pool(instance):
            # Others wait for the GPU, so nothing is read from disk again.
            return [SGLANG_ENABLE_SLEEP, SGLANG_KEEP_WEIGHTS]
        # The weights come back from disk only where a wrong result shows.
        served = (
            find_last_parameter(
                args, ["served-model-name", "served_model_name"], tokenized=tokenized
            )
            or instance.model_name
        )
        model_path = (
            find_last_parameter(args, ["model-path", "model"], tokenized=tokenized)
            or self._model_path
        )
        reloads = (
            served == model_path
            and reads_weights_twice(model, instance)
            and has_comparable_answers(model)
        )
        keeps = not reloads or (
            model.autoscaling_policy.sleep.level != "L2"
            and has_host_memory_for(weights_size(instance))
        )
        return [SGLANG_ENABLE_SLEEP] + ([SGLANG_KEEP_WEIGHTS] if keeps else [])

    def _get_observability_arguments(
        self, user_args: List[str], env: Dict[str, str]
    ) -> List[str]:
        """Build engine arguments and enable the request ID header in native logs."""
        config = self._config
        trace_endpoint = self._engine_trace_endpoint()
        log_enabled = log_export_configured(config)
        if not (log_enabled or trace_endpoint) or env.get("PYPI_PACKAGES_INSTALL"):
            return []

        options = {argument.partition("=")[0] for argument in user_args}
        if "--config" in options:
            return []

        engine_version = get_engine_version(self._model)
        arguments: List[str] = []
        # SGLang 0.5.7 added --log-requests-format json and 0.5.9 added
        # SGLANG_LOG_REQUEST_HEADERS for platform request ID correlation.
        if (
            log_enabled
            and version_in_range(engine_version or "", ">=0.5.9")
            and not env.get("SGLANG_LOG_REQUEST_HEADERS")
            and options.isdisjoint(
                (
                    "--log-requests",
                    "--log-requests-level",
                    "--log-requests-format",
                    "--log-requests-target",
                )
            )
        ):
            # SGLang's native rid is independent of the ID propagated by GPUStack.
            env.setdefault("SGLANG_LOG_REQUEST_HEADERS", "x-request-id")
            arguments.extend(
                [
                    "--log-requests",
                    "--log-requests-level",
                    "0",
                    "--log-requests-format",
                    "json",
                ]
            )
        # SGLang 0.5.12 added SGLANG_TRACE_LEVEL to avoid per-step decode span storms.
        # Restrict auto-injection to managed runner images with known OTel packages.
        if (
            trace_endpoint
            and getattr(self, "_resolved_runner_image", False)
            and version_in_range(engine_version or "", ">=0.5.12")
            and options.isdisjoint(("--enable-trace", "--otlp-traces-endpoint"))
            and allows_managed_engine_tracing(env)
        ):
            if is_native_sglang_version(engine_version) and uses_sglang_rust_server(
                self._model, env
            ):
                logger.info(
                    "Skipping automatic engine tracing for instance %s because "
                    "SGLANG_RUST_SERVER does not support --enable-trace",
                    self._model_instance.name,
                )
                return arguments
            # Keep the major stages while omitting per-step decode spans.
            env.setdefault("SGLANG_TRACE_LEVEL", "1")
            self._set_engine_trace_headers(env)
            if "--otlp-service-name" not in options:
                set_engine_trace_service_name(env, "sglang", self._model_instance.role)
            set_engine_trace_instance(
                env,
                self._model_instance.id,
                self._model_instance.name,
                self._model_instance.model_id,
                self._model_instance.role,
            )
            arguments.extend(
                ["--enable-trace", "--otlp-traces-endpoint", trace_endpoint]
            )
        return arguments

    def _build_command_args_for_diffusion(
        self, port: int, entrypoint: Optional[List[str]] = None
    ) -> Tuple[List[str], List[str]]:
        arguments = [
            "--model-path",
            self._model_path,
        ]

        # Allow version-specific command override if configured (before appending extra args)
        arguments, _ = self.build_versioned_command_args(arguments)

        # Add auto parallelism arguments if needed
        auto_parallelism_arguments = get_auto_parallelism_arguments(
            self._model.backend_parameters,
            self._model_instance,
            False,
            launch_args=[*(entrypoint or []), *arguments],
            is_diffusion=True,
        )
        arguments.extend(auto_parallelism_arguments)

        attention_arguments = self._get_attention_backend_for_diffusion()
        arguments.extend(attention_arguments)

        # Add user-defined backend parameters
        user_backend_parameters = self._flatten_backend_param()
        arguments.extend(user_backend_parameters)

        # Set host and port.
        extend_args_no_exist(
            arguments, ("--host", self._worker.ip), ("--port", str(port))
        )

        injected = self._get_injected_backend_parameters(
            arguments, user_backend_parameters, entrypoint
        )

        return arguments, injected

    def _get_attention_backend_for_diffusion(self) -> List[str]:
        if (
            find_parameter(self._model.backend_parameters, ["attention-backend"])
            is not None
        ):
            return []

        devices = self._get_selected_gpu_devices()
        if devices and all(
            (d.vendor or "").lower() == ManufacturerEnum.NVIDIA for d in devices
        ):
            spec = SpecifierSet(">=8.0,<9.0")
            in_range = True
            for d in devices:
                cap = d.compute_capability
                try:
                    v = Version(cap) if cap is not None else None
                except Exception:
                    v = None
                if v is None or v not in spec:
                    in_range = False
                    break
            if not in_range:
                return ["--attention-backend", "torch_sdpa"]

        return []

    def _get_hicache_arguments(self) -> List[str]:
        """
        Get hierarchical KV cache arguments for SGLang.
        """
        extended_kv_cache = self._model.extended_kv_cache
        if not (extended_kv_cache and extended_kv_cache.enabled):
            return []

        if extended_kv_cache.is_shared():
            # Shared mode: connector args resolved server-side are
            # snapshotted onto the instance (--enable-lmcache plus the
            # config file the serving script writes). Without an injected
            # snapshot the instance starts degraded, and the hicache flags
            # below must not fire either way.
            cache_config = getattr(
                getattr(self, "_model_instance", None), "cache_config", None
            )
            if cache_config and cache_config.injected:
                return list(cache_config.args or [])
            return []

        arguments = ["--enable-hierarchical-cache"]
        if extended_kv_cache.chunk_size and extended_kv_cache.chunk_size > 0:
            arguments.extend(
                [
                    "--page-size",
                    str(extended_kv_cache.chunk_size),
                ]
            )

        if extended_kv_cache.ram_size and extended_kv_cache.ram_size > 0:
            arguments.extend(
                [
                    "--hicache-size",
                    str(extended_kv_cache.ram_size),
                ]
            )

        if extended_kv_cache.ram_ratio and extended_kv_cache.ram_ratio > 0:
            arguments.extend(
                [
                    "--hicache-ratio",
                    str(extended_kv_cache.ram_ratio),
                ]
            )

        return arguments

    def _get_configured_ports(self) -> List[ContainerPort]:
        """Declare every reserved internal listener on each participating worker."""
        return [
            ContainerPort(internal=port)
            for port in self._port_bindings().declared_ports
        ]

    def _port_layout(self, parameters: Optional[List[str]] = None) -> SGLangPortLayout:
        """Refine possible CP port demand using the launch's cached model config."""
        native = self._smg_router_version == SGLANG_NATIVE_ROUTER_VERSION
        model = self._model
        role = getattr(self._model_instance, 'role', None)
        if role in ('encoder', 'prefill', 'decode'):
            model = model.model_copy()
            if parameters is None:
                launch = sglang_pd_launch(
                    model, role, getattr(self, 'inference_backend', None)
                )
                parameters = launch.argv
            else:
                env = {**self._family_backend_env(), **(model.env or {})}
                launch = SGLangPDLaunch(parameters, env)
            model._sglang_pd_launch = launch
        tokenized = parameters is not None
        parameters = (
            self._model.backend_parameters if parameters is None else parameters
        )
        is_mla = None
        if (
            cp_uses_attention_tcp(parameters, tokenized=tokenized)
            and not find_bool_parameter(
                parameters, ['enable-nsa-prefill-context-parallel'], tokenized=tokenized
            )
            and find_parameter(
                parameters, ['json-model-override-args'], tokenized=tokenized
            )
            is None
        ):
            try:
                config = self._get_pretrained_config()
                if config is not None and getattr(config, 'architectures', None):
                    text_config = get_hf_text_config(config)
                    if text_config is not None:
                        is_mla = getattr(text_config, 'kv_lora_rank', None) is not None
            except Exception:
                logger.debug(
                    'Model metadata unavailable; preserving conservative CP port demand'
                )
        return sglang_port_layout_for_instance(
            model,
            self._model_instance,
            is_mla=is_mla,
            backend_family=self._backend_family,
            native_router=native,
        )

    def _port_bindings(
        self,
        leader: Optional[bool] = None,
        port: Optional[int] = None,
        *,
        parameters: Optional[List[str]] = None,
    ) -> SGLangPortBindings:
        """Resolve the shared contract against this worker's published allocation."""
        if leader is None:
            worker_id = getattr(self._worker, 'id', None)
            leader = (
                self._model_instance.worker_id == worker_id
                if worker_id is not None
                else self._worker.ip
                == getattr(self._model_instance, 'worker_ip', self._worker.ip)
            )
        return self._port_layout(parameters).bind(
            self._model_instance, self._worker.ip, is_leader=leader, api_port=port
        )

    def _get_speculative_arguments(self) -> List[str]:
        """
        Get speculative arguments for SGLang.
        """

        speculative_config = self._model.speculative_config
        if not speculative_config or not speculative_config.enabled:
            return []

        arguments = []
        method = sglang_algorithm_name(speculative_config.algorithm)
        if method:
            arguments.extend(
                [
                    "--speculative-algorithm",
                    method,
                ]
            )

            if speculative_config.num_draft_tokens:
                arguments.extend(
                    [
                        "--speculative-num-draft-tokens",
                        str(speculative_config.num_draft_tokens),
                    ]
                )

            engine_version = get_engine_version(self._model)
            supports_bounds = _supports_ngram_match_window(engine_version)
            if (
                speculative_config.ngram_min_match_length
                or speculative_config.ngram_max_match_length
            ) and not supports_bounds:
                logger.warning(
                    "Ignoring ngram_min_match_length=%s and ngram_max_match_length=%s "
                    "(backend version: %s): --speculative-ngram-min-match-window-size "
                    "and --speculative-ngram-max-match-window-size were removed in "
                    "SGLang 0.5.10; using SGLang's own n-gram defaults.",
                    speculative_config.ngram_min_match_length,
                    speculative_config.ngram_max_match_length,
                    engine_version or 'unknown',
                )

            if supports_bounds and speculative_config.ngram_max_match_length:
                arguments.extend(
                    [
                        "--speculative-ngram-max-match-window-size",
                        str(speculative_config.ngram_max_match_length),
                    ]
                )

            if supports_bounds and speculative_config.ngram_min_match_length:
                arguments.extend(
                    [
                        "--speculative-ngram-min-match-window-size",
                        str(speculative_config.ngram_min_match_length),
                    ]
                )

            if speculative_config.draft_model and self._draft_model_path:
                arguments.extend(
                    [
                        "--speculative-draft-model",
                        self._draft_model_path,
                    ]
                )

            num_steps = find_parameter(
                self._model.backend_parameters, ["speculative-num-steps"]
            )
            topk = find_parameter(
                self._model.backend_parameters, ["speculative-eagle-topk"]
            )
            # The defaults are the EAGLE family's; another algorithm, e.g.
            # DFLASH, takes SGLang's own or what the parameters set.
            if (
                num_steps is None
                and topk is None
                and method in _SPECULATIVE_STEP_ALGORITHMS
            ):
                default_steps, default_topk = self._get_default_speculative_steps_topk()
                arguments.extend(
                    [
                        "--speculative-num-steps",
                        str(default_steps),
                        "--speculative-eagle-topk",
                        str(default_topk),
                    ]
                )

        return arguments

    def _get_default_speculative_steps_topk(self) -> Tuple[int, int]:
        """
        Get the default speculative steps and topk for SGLang.
        Ref: https://github.com/sgl-project/sglang/blob/67fca6b297bf0202941bde7b608c6da14f6a8776/python/sglang/srt/server_args.py#L4363
        """
        architectures = getattr(self._pretrained_config, "architectures", []) or []
        arch = architectures[0] if architectures else ""
        if arch in [
            "DeepseekV32ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV2ForCausalLM",
            "GptOssForCausalLM",
            "BailingMoeForCausalLM",
            "BailingMoeV2ForCausalLM",
        ]:
            return (3, 1)
        else:
            # The default value for all other models
            return (5, 4)


# The algorithms GPUStack gives SGLang's default steps and top-k when the
# parameters set neither.
_SPECULATIVE_STEP_ALGORITHMS = ("EAGLE", "EAGLE3", "NGRAM")


def _supports_ngram_match_window(backend_version: Optional[str]) -> bool:
    """Whether SGLang still has the n-gram match-window flags (removed in 0.5.10).

    Unknown or unparseable versions are treated as unsupported. This uses
    packaging.version rather than compare_versions, which orders 0.5.10rc0 after 0.5.10
    although that prerelease still has the flags.
    """
    if backend_version is None:
        return False
    try:
        return Version(backend_version) < Version("0.5.10")
    except InvalidVersion:
        return False


def get_auto_parallelism_arguments(
    backend_parameters: List[str],
    model_instance: ModelInstance,
    is_distributed: bool,
    *,
    launch_args: Optional[List[str]] = None,
    local_tp_template: bool = False,
    is_diffusion: bool = False,
) -> List[str]:
    """
    Get auto parallelism arguments for SGLang based on GPU configuration.
    """
    if is_diffusion:
        if has_sglang_diffusion_parallelism(launch_args or (), backend_parameters):
            return []
        gpu_count = len(model_instance.gpu_indexes or [])
        # A diffusion launch takes its device count from ``--num-gpus``; the
        # engine raises ``num_gpus`` to the parallel width only for text
        # models, so a command carrying ``--tp-size`` alone fails to start
        # (sgl-project/sglang#18863). ``--tp-size`` is left to the command.
        return ["--num-gpus", str(gpu_count)] if gpu_count > 1 else []

    arguments = []

    if find_parameter(backend_parameters, SGLANG_WEIGHT_OPTIONS) is not None:
        return []

    # A command declaring only DPA still needs TP inferred from the allocation.
    declared = {}
    if launch_args:
        declared = sglang_command_parallelism(launch_args, backend_parameters)
    if is_distributed:
        tp, pp = cal_distributed_parallelism_arguments(model_instance)
        # A template using {{gpu_count}} names only the local TP group.
        # Preserve the inferred stages across nodes for that layout.
        if declared == {"tp-size": tp} or (
            local_tp_template
            and declared == {"tp-size": tp, "pp-size": 1}
            and pp == 1 + len(model_instance.distributed_servers.subordinate_workers)
        ):
            return ["--pp-size", str(pp)]
        if declared:
            return []
        return [
            "--tp-size",
            str(tp),
            "--pp-size",
            str(pp),
        ]

    gpu_count = len(model_instance.gpu_indexes or [])
    if not declared and gpu_count > 1:
        arguments.extend(["--tp-size", str(gpu_count)])

    return arguments


def get_metrics_arguments(
    backend_parameters: List[str], env: Optional[Dict[str, str]] = None
) -> List[str]:
    """
    Get metrics flag for SGLang.
    """

    metrics_flag = find_parameter(
        backend_parameters,
        ["enable-metrics"],
    )

    if metrics_flag is not None:
        return []

    if env and env.get("GPUSTACK_DISABLE_METRICS"):
        return []

    return ["--enable-metrics"]


def get_access_log_arguments(
    backend_parameters: List[str], backend_version: Optional[str] = None
) -> List[str]:
    """
    Get default SGLang access log filter arguments.
    --uvicorn-access-log-exclude-prefixes was introduced in SGLang v0.5.8.post1.
    """
    if not backend_version_in_range(backend_version, ">=0.5.8.post1"):
        return []

    access_log_filter = find_parameter(
        backend_parameters,
        ["uvicorn-access-log-exclude-prefixes"],
    )
    if access_log_filter is not None:
        return []

    return ["--uvicorn-access-log-exclude-prefixes", "/metrics"]


def get_cache_report_arguments(
    backend_parameters: List[str], backend_version: Optional[str] = None
) -> List[str]:
    """
    Auto-inject SGLang's --enable-cache-report so OpenAI responses include
    `usage.prompt_tokens_details.cached_tokens`. The flag has existed since
    SGLang v0.3.4. RadixAttention prefix caching is on by default, so no
    separate cache-enable flag is needed.
    """
    if not backend_version_in_range(backend_version, ">=0.3.4"):
        return []
    if find_bool_parameter(backend_parameters, ["enable-cache-report"]):
        return []
    return ["--enable-cache-report"]
