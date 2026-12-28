"""MindIE-Motor Coordinator in an isolated CPU workload."""

import json
import logging
import re
import traceback
from pathlib import Path
from typing import Optional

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
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum, ModelInstanceStateEnum
from gpustack.server.pd.motor_config import MOTOR_RUN_DIR
from gpustack.utils.motor_kv_conductor import MOTOR_ENTRYPOINT
from gpustack.worker.backends.custom import CustomServer
from gpustack.worker.motor_deployer import (
    MotorDockerDeployer,
    MotorKubernetesDeployer,
    motor_environment,
)
from gpustack.worker.pd_router import apply_managed_router
from gpustack.worker.tokenizer_assets import TokenizerAssetError, read_tokenizer_files

logger = logging.getLogger(__name__)

_AUTH_HEADER_RE = re.compile(
    r"(Authorization\s*[:=]\s*(?:(?:Bearer|Basic)\s+)?)([^\s,'\";}\]]+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(
    r"(\b(?:Bearer|Basic)\s+)([^\s,'\";}\]]+)",
    re.IGNORECASE,
)
_SECRET_FIELD_RE = re.compile(
    r"""((?:["']?\b(?:[\w-]*management[_-]?key|"""
    r"""[\w-]*(?:auth|access|api)[_-]?(?:token|key)|"""
    r"""secret|password|token)\b["']?)\s*[:=]\s*["']?)([^"'\s,;}\]]+)""",
    re.IGNORECASE,
)


def _sanitize_error_text(text: str, *secrets: Optional[str]) -> str:
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _BEARER_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_FIELD_RE.sub(r"\1[REDACTED]", sanitized)
    return sanitized


def _format_error_chain(error: BaseException, *secrets: Optional[str]) -> str:
    parts = []
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        detail = _sanitize_error_text(str(current), *secrets)
        parts.append(
            f"{type(current).__name__}: {detail}" if detail else type(current).__name__
        )
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__ and current.__context__ is not None:
            current = current.__context__
        else:
            current = None
    return " <- ".join(parts)


class MotorServer(CustomServer):
    def _handle_error(self, error: Exception):
        message = (
            str(error)
            if isinstance(error, TokenizerAssetError)
            else "Motor Coordinator launch failed. Check the CPU image and runtime."
        )
        secret = getattr(self, "_motor_management_key", None)
        secret_value = secret.get_secret_value() if secret is not None else None
        self._motor_management_key = None
        detail = _format_error_chain(error, secret_value)
        logger.warning("%s (%s)", message, detail)
        if error.__traceback__ is not None:
            sanitized_tb = _sanitize_error_text(
                "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                ),
                secret_value,
            )
            logger.debug("Motor Coordinator launch traceback:\n%s", sanitized_tb)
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
        projected = apply_managed_router(self._model_spec or model, "router")
        if self.inference_backend is None:
            # Motor launches from the bound plan and a generated Coordinator config.
            self.inference_backend = InferenceBackend(
                backend_name=BackendEnum.CUSTOM.value
            )
        return projected

    def _start(self):
        instance = self._model_instance
        material = get_motor_launch_material(self._clientset, instance)
        self._motor_management_key = material.management_key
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
        frozen_entrypoints = (
            getattr(self._model, "_frozen_pd_entrypoints", None)
            or getattr(
                getattr(self, "_model_spec", None), "_frozen_pd_entrypoints", None
            )
            or {}
        )
        frozen_entrypoint = frozen_entrypoints.get("router")
        container = Container(
            name="default",
            image=image,
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            execution=ContainerExecution(
                command=list(frozen_entrypoint or MOTOR_ENTRYPOINT),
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
        workload = self._transform_workload_plan(plan, accelerator_free=True)
        # Motor's CPU deployers apply this environment directly. The snapshot
        # supplies the user inputs before the managed Router adds its defaults.
        snapshot = getattr(self, "_model_config_snapshot", None)
        self._configured_launch_env = dict(snapshot.env or {}) if snapshot else {}
        self._record_workload_env(workload, runtime_env)
        deployer.create(workload=workload)
        self._motor_management_key = None
