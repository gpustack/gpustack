"""How a Kubernetes node refuses a Pod the GPU of a resource pool.

Kubernetes counts the GPUs of a node together, and does not know that some are set
aside. So it may send a Pod to a node that then has nothing for it. Such a Pod has
failed for good, although nothing is wrong with what it was to run.
"""

import re

from gpustack.schemas.models import POOL_GPU_IN_USE, POOL_GPU_UNHEALTHY

POOL_WAITS = (POOL_GPU_IN_USE, POOL_GPU_UNHEALTHY)
"""What the ``state_message`` of a replica says while its Pod waits for the GPU."""

# The GPUStack operator: to a Pod outside of the pool, or to one of the pool.
_BY_OPERATOR = re.compile(
    r"may take only accelerators .*?"
    r"(?:(?P<pool>of resource pool )|outside every .*: it belongs to resource pool )"
)
# The kubelet, which hears a moment later than the operator that a GPU is given out
# in another way. It says the same of a GPU that is broken.
_BY_KUBELET = re.compile(
    r"Allocate failed due to (?:"
    r"no healthy devices present; cannot allocate unhealthy devices"
    r"|requested number of devices unavailable for"
    r") [\w.-]+/[\w.-]+"
)


def refuses_own_gpu(message: str) -> bool:
    """Whether the operator says that others use the GPU of the Pod's pool."""
    refused = _BY_OPERATOR.search(message)
    return refused is not None and refused["pool"] is not None


def refuses_foreign_gpu(message: str) -> bool:
    """Whether the operator says that the GPU is set aside for a pool."""
    refused = _BY_OPERATOR.search(message)
    return refused is not None and refused["pool"] is None


def finds_no_device(message: str) -> bool:
    """Whether the kubelet says that it has no GPU to give, or only broken ones."""
    return _BY_KUBELET.search(message) is not None
