"""MindIE-Motor Coordinator in an isolated CPU workload."""

import json
import logging
from pathlib import Path

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerFile,
    ContainerPort,
    ContainerRestartPolicyEnum,
    WorkloadPlan,
)

from gpustack.client.motor_client import get_motor_launch_material
from gpustack.schemas.models import ModelInstanceStateEnum
from gpustack.server.motor_config import MOTOR_ENTRYPOINT, MOTOR_RUN_DIR
from gpustack.worker.backends.custom import CustomServer
from gpustack.worker.motor_deployer import (
    MotorDockerDeployer,
    MotorKubernetesDeployer,
    motor_environment,
)
from gpustack.worker.pd_router import apply_managed_router
from gpustack.worker.tokenizer_assets import read_tokenizer_files

logger = logging.getLogger(__name__)


class MotorServer(CustomServer):
    def _handle_error(self, error: Exception):
        message = "Motor Coordinator launch failed. Check the CPU image and runtime."
        try:
            self._update_model_instance(
                self._model_instance.id,
                state=ModelInstanceStateEnum.ERROR,
                state_message=message,
            )
        except Exception:
            logger.warning("Failed to report Motor Coordinator launch outcome")
        raise RuntimeError(message) from None

    def _apply_managed_router(self, model):
        return apply_managed_router(
            self._model_spec or model,
            "router",
            inference_backend=self.inference_backend,
        )

    def _start(self):
        instance = self._model_instance
        material = get_motor_launch_material(self._clientset, instance)
        affinity = material.conductor_endpoint is not None
        tokenizer = (
            read_tokenizer_files(Path(self._model_path), router="Motor KV affinity")
            if affinity
            else None
        )
        env = self._model.env or {}
        deployer = MotorDockerDeployer(
            material.management_key,
            material.coordinator_config,
            env,
            tokenizer_files=tokenizer,
        )
        if not deployer.is_supported():
            if affinity:
                raise ValueError("Motor KV affinity requires Docker tokenizer staging")
            deployer = MotorKubernetesDeployer(
                material.management_key, material.coordinator_config, env
            )
            if not deployer.is_supported():
                raise ValueError("Motor requires a supported CPU runtime")

        runtime_env = motor_environment(env, tokenizer_offline=affinity)
        ports = [instance.port] + [
            instance.named_ports[name].base for name in ("management", "prometheus")
        ]
        image = self._get_configured_image()
        if not image:
            raise ValueError("Motor requires the bound CPU image")
        config_file = (
            [
                ContainerFile(
                    path=f"{MOTOR_RUN_DIR}/coordinator.json",
                    content=json.dumps(material.coordinator_config),
                    mode=0o444,
                )
            ]
            if isinstance(deployer, MotorKubernetesDeployer)
            else None
        )
        container = Container(
            name="default",
            image=image,
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            execution=ContainerExecution(
                command=list(MOTOR_ENTRYPOINT),
                privileged=False,
                run_as_user=1000,
                run_as_group=1000,
            ),
            resources=self._get_configured_resources(),
            envs=[
                ContainerEnv(name=key, value=value)
                for key, value in runtime_env.items()
            ],
            ports=[ContainerPort(internal=port, external=port) for port in ports],
            files=config_file,
        )
        plan = WorkloadPlan(
            name=self._get_deployment_metadata().name,
            host_network=True,
            host_ipc=False,
            pid_shared=False,
            shm_size=1 << 30,
            run_as_user=1000,
            run_as_group=1000,
            fs_group=1000,
            containers=[container],
        )
        deployer.create(
            workload=self._transform_workload_plan(plan, accelerator_free=True)
        )
