"""How a Kubernetes node refuses a Pod the GPU of a resource pool.

Kubernetes counts the GPUs of a node together. A Pod can be rejected when the
GPU it was assigned is unavailable, even when the node has free GPUs.
"""

import re

from gpustack.schemas.models import POOL_GPU_IN_USE, POOL_GPU_UNHEALTHY

POOL_WAITS = (POOL_GPU_IN_USE, POOL_GPU_UNHEALTHY)
"""What the ``state_message`` of a replica says while its Pod waits for the GPU."""

_BY_OPERATOR = re.compile(r"may take only required accelerators ")
# The kubelet, which hears a moment later than the operator that a GPU is given out
# in another way. It says the same of a GPU that is broken.
_BY_KUBELET = re.compile(
    r"Allocate failed due to (?:"
    r"no healthy devices present; cannot allocate unhealthy devices"
    r"|requested number of devices unavailable for"
    r") [\w.-]+/[\w.-]+"
)


def refuses_own_gpu(message: str) -> bool:
    """Whether the operator rejected an allocation for the Pod's required GPU."""
    return _BY_OPERATOR.search(message) is not None


def finds_no_device(message: str) -> bool:
    """Whether the kubelet says that it has no GPU to give, or only broken ones."""
    return _BY_KUBELET.search(message) is not None
