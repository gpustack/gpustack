"""Read the identity of the Docker Engine used by GPUStack's Docker runtime."""

from typing import Optional

from docker.errors import DockerException
from gpustack_runtime.deployer import DockerDeployer, OperationError, _DEPLOYERS_MAP
from requests.exceptions import RequestException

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
    deployer = _DEPLOYERS_MAP["docker"]
    try:
        if not isinstance(deployer, DockerDeployer) or not deployer.is_supported():
            return None
        return docker_daemon_id_on(deployer._client)
    except (DockerException, RequestException):
        return None
