"""Deployment resource declarations shared by scheduling and container creation."""

from gpustack.utils.model_env import (
    NON_MODEL_MIN_RAM_BYTES,
    NON_MODEL_WORKLOAD_ENV,
    get_non_model_cpu_claim,
    get_ram_claim_from_model_env,
    non_model_workload_enabled,
)
from gpustack.schemas.models import (
    ModelSpecBase,
    RoleResources,
    ROUTER_DEFAULT_MEMORY,
)

__all__ = [
    "NON_MODEL_WORKLOAD_ENV",
    "non_model_workload_enabled",
    "non_model_workload_resources",
]


def non_model_workload_resources(model: ModelSpecBase) -> RoleResources:
    """Read CPU and memory requirements for a non-model workload.

    RAM defaults to 2 GiB for both scheduling and the container memory limit.
    Environment declarations override it; CPU remains unset unless declared.
    """
    memory = get_ram_claim_from_model_env(
        model, strict=True, minimum=NON_MODEL_MIN_RAM_BYTES
    )
    return RoleResources(
        cpu=get_non_model_cpu_claim(model),
        memory=memory if memory is not None else ROUTER_DEFAULT_MEMORY,
    )
