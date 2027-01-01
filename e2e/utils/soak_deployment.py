"""Deployment inputs and target resolution for engine soak scenarios."""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig, SoakConfig
from e2e.utils.models import ModelHelper

logger = logging.getLogger(__name__)


@dataclass
class SoakTarget:
    """A resolved model and the replica layout the soak should observe."""

    model: dict
    name: str
    replica_count: int
    managed: bool
    startup: dict


def resolved_repo_id(e2e_config: E2EConfig) -> str:
    return e2e_config.soak.deployment.repo_id or e2e_config.models.default_model


def resolved_source(e2e_config: E2EConfig) -> str:
    return e2e_config.soak.deployment.source or e2e_config.models.source


def resolved_deploy_timeout(e2e_config: E2EConfig) -> int:
    return e2e_config.soak.deployment.deploy_timeout or e2e_config.models.deploy_timeout


def deployment_backend_parameters(soak: SoakConfig) -> list:
    return [
        *soak.deployment.backend_parameters,
        "--gpu-memory-utilization",
        str(soak.gpu_memory_utilization),
    ]


def deployment_kwargs(
    e2e_config: E2EConfig,
    soak: SoakConfig,
    name: str,
    version: Optional[str],
) -> dict:
    """Build the ModelHelper deployment arguments shared by soak checks."""
    deployment = soak.deployment
    kwargs = {
        "repo_id": resolved_repo_id(e2e_config),
        "source": resolved_source(e2e_config),
        "name": name,
        "backend": "vLLM",
        "replicas": 1,
        "backend_version": version,
        "backend_parameters": deployment_backend_parameters(soak),
        "wait": True,
        "timeout": resolved_deploy_timeout(e2e_config),
    }
    if deployment.env:
        kwargs["env"] = dict(deployment.env)
    if deployment.gpu_selector:
        kwargs["gpu_selector"] = dict(deployment.gpu_selector)
    if deployment.worker_selector:
        kwargs["worker_selector"] = dict(deployment.worker_selector)
    return kwargs


def _restart_counts(instances: list) -> Dict[str, Optional[int]]:
    return {instance["name"]: instance.get("restart_count") for instance in instances}


def deploy_managed_target(
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    soak: SoakConfig,
    name: str,
    version: Optional[str],
) -> SoakTarget:
    """Deploy a fresh soak model and scale its replicas one at a time."""
    leftover = model_helper.client.get_model_by_name(name)
    if leftover:
        logger.info(f"Removing leftover soak model {leftover['id']}")
        model_helper.delete_model_and_wait(leftover["id"])

    started = time.time()
    model = model_helper.deploy_model(
        **deployment_kwargs(e2e_config, soak, name, version)
    )
    for count in range(2, soak.replicas + 1):
        model = model_helper.scale_model(
            model["id"],
            count,
            wait=True,
            timeout=resolved_deploy_timeout(e2e_config),
        )
    instances = model_helper.get_model_instances(model["id"])
    assert (
        len(instances) == soak.replicas
    ), f"Expected {soak.replicas} replicas, found {len(instances)}"
    startup = {
        "elapsed_s": round(time.time() - started),
        "restart_counts": _restart_counts(instances),
    }
    return SoakTarget(model, name, len(instances), True, startup)


def attach_existing_target(
    client: GPUStackClient,
    model_helper: ModelHelper,
    name: str,
) -> SoakTarget:
    """Resolve an existing running model without modifying its deployment."""
    model = client.get_model_by_name(name)
    if model is None:
        raise ValueError(f"Existing soak model {name!r} was not found")
    instances = model_helper.get_model_instances(model["id"])
    running = [instance for instance in instances if instance.get("state") == "running"]
    assert running, f"Existing soak model {name!r} has no running instances"
    assert len(running) == len(
        instances
    ), f"Existing soak model {name!r} has instances that are not running"
    startup = {
        "elapsed_s": 0,
        "restart_counts": _restart_counts(instances),
    }
    return SoakTarget(model, model["name"], len(running), False, startup)


def prepare_target(
    client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    soak: SoakConfig,
    default_name: str,
    version: Optional[str],
) -> SoakTarget:
    """Deploy or attach to the configured model for a soak run."""
    deployment = soak.deployment
    if deployment.mode == "managed":
        return deploy_managed_target(
            model_helper,
            e2e_config,
            soak,
            deployment.name or default_name,
            version,
        )
    if deployment.mode == "existing":
        return attach_existing_target(client, model_helper, deployment.name)
    raise ValueError(f"Unsupported soak deployment mode: {deployment.mode}")


def _parameter_value(parameters: list, name: str) -> Optional[str]:
    value = None
    for index, parameter in enumerate(parameters):
        if parameter == name and index + 1 < len(parameters):
            value = parameters[index + 1]
        elif parameter.startswith(f"{name}="):
            value = parameter.split("=", 1)[1]
    return value


def _env_fingerprint(env: Dict[str, str]) -> str:
    if not env:
        return ""
    canonical = json.dumps(env, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scenario_for_target(
    e2e_config: E2EConfig,
    soak: SoakConfig,
    version: Optional[str],
    target: SoakTarget,
) -> dict:
    """Describe the resolved deployment without exposing environment values."""
    model = target.model
    deployment = soak.deployment
    parameters = model.get("backend_parameters")
    if parameters is None:
        parameters = deployment_backend_parameters(soak) if target.managed else []
    env = model.get("env") if model.get("env") is not None else deployment.env
    gpu_selector = model.get("gpu_selector") or deployment.gpu_selector
    worker_selector = model.get("worker_selector") or deployment.worker_selector
    gpu_utilization = (
        soak.gpu_memory_utilization
        if target.managed
        else _parameter_value(parameters, "--gpu-memory-utilization")
    )
    return {
        "model": (
            model.get("huggingface_repo_id")
            or model.get("model_scope_model_id")
            or resolved_repo_id(e2e_config)
        ),
        "backend": model.get("backend") or "vLLM",
        "backend_version": model.get("backend_version") or version,
        "replicas": target.replica_count,
        "gpu_memory_utilization": gpu_utilization,
        "concurrency": soak.concurrency,
        # A run under an overload curve is a different test from a
        # sustained one; exposure must not add them up as one scenario.
        "load_profile": soak.load.profile,
        "deployment": {
            "mode": "managed" if target.managed else "existing",
            "source": model.get("source") or resolved_source(e2e_config),
            "backend_parameters": list(parameters),
            "env_sha256": _env_fingerprint(env),
            "gpu_selector": gpu_selector,
            "worker_selector": worker_selector,
        },
    }
