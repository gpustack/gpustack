"""Read the identity of the Docker Engine used by GPUStack's Docker runtime."""

import logging
from typing import Optional

from docker.errors import DockerException
from gpustack_runtime import deployer as runtime_deployer
from gpustack_runtime.deployer import DockerDeployer, OperationError
from requests.exceptions import RequestException

from gpustack.utils.model_instance_workers import (
    model_instance_requires_docker_gpu_stop,
)

logger = logging.getLogger(__name__)
DOCKER_DAEMON_ID = "gpustack.ai/docker-daemon-id"


def docker_daemon_id_on(client) -> Optional[str]:
    if client is None:
        return None
    try:
        info = client.info()
    except (DockerException, RequestException):
        return None
    identity = info.get("ID") if isinstance(info, dict) else None
    if isinstance(identity, str) and 0 < len(identity.strip()) <= 128:
        return identity.strip()
    return None


def require_docker_daemon(client, expected: Optional[str]) -> None:
    if not expected or docker_daemon_id_on(client) != expected:
        raise OperationError("Docker GPU workload requires the original Docker daemon")


def read_docker_daemon_id() -> Optional[str]:
    """Read the Engine identity without trusting cached Worker inventory."""
    # Docker is first in the pinned Runtime's dispatch order. Its persistent
    # client identifies the same endpoint used for get/list/delete. Checking
    # unrelated runtimes can make an otherwise healthy Worker fail collection.
    try:
        deployer = runtime_deployer._DEPLOYERS_MAP["docker"]
        if not isinstance(deployer, DockerDeployer):
            logger.error(
                "Unexpected Docker deployer in gpustack-runtime: %s", type(deployer)
            )
            return None
        if not deployer.is_supported():
            return None
        return docker_daemon_id_on(deployer._client)
    except (AttributeError, KeyError):
        logger.exception(
            "Cannot access the Docker client in the installed gpustack-runtime"
        )
        return None
    except (DockerException, RequestException):
        return None


def docker_daemon_report_fields(instance) -> dict:
    """Attach the observed Engine identity to reports for protected allocations."""
    if model_instance_requires_docker_gpu_stop(instance):
        return {"docker_daemon_id": read_docker_daemon_id()}
    return {}
