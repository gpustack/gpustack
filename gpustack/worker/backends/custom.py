import logging
import os
import shlex
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from gpustack.logging import log_export_configured
from gpustack.schemas.models import (
    ModelInstanceDeploymentMetadata,
    RoleNameEnum,
    find_role,
    role_backend_field,
    role_takes_no_accelerator,
)
from gpustack.utils.command import format_backend_parameters
from gpustack.utils.envs import sanitize_env
from gpustack.utils.runtime import set_container_rdma
from gpustack.utils.model_instance_workers import WORKLOAD_RESTART_COUNT_LABEL
from gpustack.utils.model_tokenizer import TokenizerAssetError
from gpustack.utils.pd_router_launch import (
    MODEL_PATH_PLACEHOLDER,
    is_isolated_catalog_router,
    standalone_router_model_files,
)
from gpustack.worker.backends.base import InferenceServer, is_ascend
from gpustack.worker.motor_deployer import private_cpu_deployer
from gpustack.worker.pd_router import apply_router_observability, is_managed_router
from gpustack.worker.sglang_pd_router import TOKENIZER_TEMPLATE, bind_sglang_tokenizer
from gpustack.worker.tokenizer_assets import (
    SGLANG_TOKENIZER_DIR,
    validate_tokenizer_directory,
)

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerProfileEnum,
    WorkloadPlan,
    create_workload,
    ContainerRestartPolicyEnum,
)

logger = logging.getLogger(__name__)

# A router needs descriptors for both incoming and backend connections.
_MANAGED_ROUTER_COMMAND_SCRIPT = r"""#!/bin/sh
# Linux runner shells support soft/hard nofile flags.
# shellcheck disable=SC3045
set -e

target=65536
soft=$(ulimit -Sn)
hard=$(ulimit -Hn)
if [ "$hard" != unlimited ] && [ "$hard" -lt "$target" ]; then
    echo "Warning: PD router nofile hard limit $hard is below $target;" \
        "using the hard limit." >&2
    target=$hard
fi
if [ "$soft" != unlimited ] && [ "$soft" -lt "$target" ]; then
    if ! ulimit -Sn "$target"; then
        echo "Failed to raise PD router nofile soft limit from $soft to $target" \
            "(hard=$hard)." >&2
        exit 1
    fi
fi
echo "PD router nofile limits: soft=$(ulimit -Sn), hard=$(ulimit -Hn)" >&2
exec "$@"
"""


class CustomServer(InferenceServer):
    """
    Generic pluggable inference server backend with container management capabilities.

    This backend allows users to specify any command and automatically handles:
    - Command path resolution
    - Version management
    - Environment variable setup
    - Model path and port configuration
    - Backend parameters passing
    - Error handling and logging
    - Container management operations (logs, stop, status, etc.)

    Usage:
        Set model.backend_command to specify the command name (e.g., "vllm", "custom-server")
        The backend will automatically call get_command_path(command_name) to resolve the path.
    """

    _standalone_tokenizer_directory: Optional[Path] = None

    def start(self):
        try:
            self._start()
        except Exception as e:
            self._handle_error(e)

    def _start(self):
        logger.info(
            f"Starting custom backend model instance: {self._model_instance.name}"
        )

        deployment_metadata = self._get_deployment_metadata()

        env = self._get_configured_env(
            is_distributed=deployment_metadata.distributed,
        )

        launch = getattr(self, '_router_launch', None)
        command = (
            launch.entrypoint
            if launch is not None
            else self._get_configured_entrypoint()
        )

        command_script = None
        source_model = getattr(self, "_model_spec", None) or self._model
        role_name = getattr(self._model_instance, "role", None)
        if command and not role_takes_no_accelerator(source_model, role_name):
            # A prep script replaces the image entrypoint, so only wrap
            # workloads whose entrypoint is explicit here. Images that rely on
            # their own ENTRYPOINT must be left untouched.
            command_script = self._get_serving_command_script(env)

        command_args, injected = self._build_command_args(entrypoint=command)

        try:
            self._update_model_instance(
                self._model_instance.id,
                injected_backend_parameters=format_backend_parameters(injected) or None,
            )
        except Exception as e:
            logger.warning(
                "Failed to persist injected backend parameters for "
                f"{self._model_instance.name}: {e}"
            )

        self._create_workload(
            deployment_metadata=deployment_metadata,
            command=command,
            command_script=command_script,
            command_args=command_args,
            env=env,
        )

    def _create_workload(
        self,
        deployment_metadata: ModelInstanceDeploymentMetadata,
        command: Optional[List[str]],
        command_args: List[str],
        env: Dict[str, str],
        command_script: Optional[str] = None,
    ):
        image = self._get_configured_image()
        if not image:
            raise ValueError("Failed to get Custom backend image")

        resources = self._get_configured_resources()

        ports = self._get_configured_ports()

        # Read container config from environment variables
        container_config = self._get_container_env_config(env)

        role_name = getattr(self._model_instance, "role", None)
        source_model = self._model_spec or self._model
        role = find_role(source_model, role_name)
        accelerator_free = role_takes_no_accelerator(source_model, role_name)
        isolate_router = is_isolated_catalog_router(source_model, role_name)
        tokenizer_directory = self._standalone_tokenizer_directory
        mounts = [] if isolate_router else self._get_configured_mounts()
        # Only the bundled Runner is known to support the shell wrapper.
        managed_router = is_managed_router(source_model, role_name)
        launch = getattr(self, '_router_launch', None)
        backend_command = bool(launch and launch.uses_backend_command)
        frozen_router = getattr(source_model, "_frozen_pd_router", None)
        if frozen_router is not None:
            image_overridden = frozen_router.image_source != "engine"
        else:
            image_overridden = bool(
                role_backend_field(role, "image_name", source_model.image_name)
                if role
                else source_model.image_name
            )
        use_recipe_defaults = (
            managed_router
            and launch
            and launch.source == "recipe"
            and not image_overridden
            and not command
        )
        if use_recipe_defaults:
            command_args = apply_router_observability(
                source_model.disaggregation.mode,
                command_args,
                env,
                log_enabled=log_export_configured(self._config),
                trace_endpoint=self._engine_trace_endpoint(),
                instance=self._model_instance,
                trace_headers=(
                    self._clientset.headers
                    if self._config._local_trace_proxy_endpoint
                    else None
                ),
            )
        if managed_router and not backend_command and image_overridden and not command:
            if not command_args:
                raise ValueError("Managed PD router requires an explicit command")
            # A Router template is a complete command. Override an upstream
            # image's application ENTRYPOINT instead of passing it another
            # executable as a positional argument. No shell is needed.
            command, command_args = command_args[:1], command_args[1:]
        if managed_router and not backend_command and not image_overridden:
            if not command and not command_args:
                raise ValueError("Managed PD router requires an explicit command")
            router_command = [
                "/bin/sh",
                "-c",
                _MANAGED_ROUTER_COMMAND_SCRIPT,
                "gpustack-pd-router",
            ]
            if command:
                command_args = command + command_args
                command = router_command
            else:
                # Keep the image's init entrypoint in front of the router.
                command_args = router_command + command_args

        if command_script:
            command, command_args = self._override_entrypoint(
                command, command_args, command_script
            )

        run_container = Container(
            image=image,
            name="default",
            profile=ContainerProfileEnum.RUN,
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            execution=ContainerExecution(
                privileged=not accelerator_free,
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
            mounts=mounts,
            resources=resources,
            ports=ports,
        )
        if not accelerator_free and self._should_enable_rdma(resources):
            set_container_rdma(run_container)

        host_ipc = self._host_ipc_enabled()
        shm_size = self._resolve_shm_size(
            container_config, resources, host_ipc=host_ipc
        )

        logger.info(
            f"Creating custom backend container workload: {deployment_metadata.name}"
        )
        logger.info(
            f"With image: {image}, "
            f"command: [{' '.join(command) if command else ''}], "
            f"arguments: [{' '.join(command_args)}], "
            f"ports: [{','.join([str(port.internal) for port in ports])}], "
            f"shm_size: {self._format_shm_size_for_log(shm_size, host_ipc)}, "
            f"host_ipc: {host_ipc}, "
            f"envs(inconsistent input items mean unchangeable):{os.linesep}"
            f"{os.linesep.join(f'{k}={v}' for k, v in sorted(sanitize_env(env).items()))}"
        )

        labels = None
        if self._model_instance.role == RoleNameEnum.ROUTER.value:
            labels = {
                WORKLOAD_RESTART_COUNT_LABEL: str(
                    getattr(self._model_instance, "restart_count", None) or 0
                )
            }
        workload_plan = WorkloadPlan(
            name=deployment_metadata.name,
            labels=labels,
            host_network=True,
            host_ipc=host_ipc,
            shm_size=shm_size,
            containers=[run_container],
            run_as_user=container_config.user,
            run_as_group=container_config.group,
        )
        workload_plan = self._transform_workload_plan(
            workload_plan, accelerator_free=accelerator_free
        )
        if isolate_router:
            runtime_env = {
                item.name: item.value for item in workload_plan.containers[0].envs
            }
            # The Router runs as UID 1000. Unless the deployment sets them,
            # point caches (such as a Hub tokenizer download) at a writable path.
            runtime_env.setdefault('HOME', '/tmp')
            runtime_env.setdefault('TMPDIR', '/tmp')
            deployer = private_cpu_deployer(
                runtime_env, tokenizer_directory=tokenizer_directory
            )
            deployer.create(workload=workload_plan)
        else:
            create_workload(workload_plan)

        logger.info(
            f"Created custom backend container workload: {deployment_metadata.name}"
        )

    def _get_configured_env(self, is_distributed: bool = False) -> Dict[str, str]:
        """
        Get environment variables for the custom backend service.
        """
        env = super()._get_configured_env()

        if is_distributed:
            self._set_distributed_env(env)

        if is_ascend(self._get_selected_gpu_devices()):
            self._set_ascend_env(env)

        return env

    def _bind_standalone_router_tokenizer(
        self, model, role_name: str, command_args: List[str]
    ) -> List[str]:
        """Expose the deployment tokenizer only as the Router's read-only mount.

        The isolated Router sees `{{model_path}}` as that mount: rendered
        overrides already point there, and the recipe's tokenizer template is
        mapped here once the Worker has validated the directory to mount.
        """
        if standalone_router_model_files(model, role_name) != 'tokenizer':
            return command_args
        if not self._model_path:
            raise TokenizerAssetError(
                'Standalone Router requires a resolved deployment tokenizer'
            )
        self._standalone_tokenizer_directory = validate_tokenizer_directory(
            Path(self._model_path)
        )
        return [
            arg.replace(MODEL_PATH_PLACEHOLDER, SGLANG_TOKENIZER_DIR)
            for arg in command_args
        ]

    def _build_command_args(
        self, entrypoint: Optional[List[str]] = None
    ) -> Tuple[List[str], List[str]]:
        self._standalone_tokenizer_directory = None
        command_args = []

        source_model = getattr(self, "_model_spec", None) or self._model
        role_name = getattr(self._model_instance, "role", None)
        isolated_catalog_router = is_isolated_catalog_router(source_model, role_name)
        if is_managed_router(source_model, role_name):
            # Router commands have already been rendered into quoted argv.
            # Substituting again would interpret template-looking runtime data.
            command_args = shlex.split(self._model.run_command or "")
            from gpustack.server.pd.mode_catalog import pd_mode_for_model
            from gpustack.utils.pd_router_launch import resolve_router_launch

            mode = pd_mode_for_model(source_model)
            if (
                mode
                and mode.router
                and mode.router.sglang_kv_events
                and TOKENIZER_TEMPLATE in command_args
                and not isolated_catalog_router
            ):
                command_args = bind_sglang_tokenizer(command_args, self._model_path)
            launch = getattr(self, '_router_launch', None) or resolve_router_launch(
                source_model
            )
            # Parameters are appended below; they cannot replace a full Router
            # invocation. Backend-defined commands retain their entrypoint/args contract.
            if not launch.uses_backend_command and (
                not command_args or not command_args[0]
            ):
                raise ValueError("Managed PD router requires an explicit command")
        elif getattr(source_model, "_frozen_pd_mode", None) is not None:
            command_args, _ = self.build_versioned_command_args(
                [], port=self._get_serving_port()
            )
        else:
            selected_gpu_indexes = sorted(
                d.index for d in self._get_selected_gpu_devices()
            )

            command_args_inline = self.inference_backend.replace_command_param(
                version=self._model.backend_version,
                model_path=self._model_path,
                port=self._get_serving_port(),
                worker_ip=self._worker.ip,
                model_name=self._model.name,
                gpu_count=len(selected_gpu_indexes),
                gpu_ids=selected_gpu_indexes,
                command=self._model.run_command,
                env=self._model.env,
            )
            if command_args_inline:
                command_args = shlex.split(command_args_inline)

        # Add user-defined backend parameters
        user_backend_parameters = self._flatten_backend_param()
        command_args.extend(user_backend_parameters)

        if isolated_catalog_router:
            # Bind before reporting injected parameters so no template persists.
            command_args = self._bind_standalone_router_tokenizer(
                source_model, role_name, command_args
            )

        injected = self._get_injected_backend_parameters(
            command_args, user_backend_parameters, entrypoint
        )

        return command_args, injected
