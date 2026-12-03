"""Parse deployment environment values without scheduler or worker imports."""

import logging
import math
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from gpustack.schemas.models import ModelSpecBase

MODEL_RAM_CLAIM_ENV = "GPUSTACK_MODEL_RAM_CLAIM"
MODEL_CPU_CLAIM_ENV = "GPUSTACK_MODEL_CPU_CLAIM"
NON_MODEL_WORKLOAD_ENV = "GPUSTACK_NON_MODEL_WORKLOAD"
NON_MODEL_MIN_RAM_BYTES = 64 * 1024**2

logger = logging.getLogger(__name__)


def non_model_workload_enabled(model: "ModelSpecBase") -> bool:
    """Read the deployment's opt-in for a service that loads no model weights."""
    value = (getattr(model, "env", None) or {}).get(NON_MODEL_WORKLOAD_ENV, "")
    return str(value).strip().lower() in {"true", "1", "yes", "on"}


def get_ram_claim_from_model_env(
    model: "ModelSpecBase", *, strict: bool = False, minimum: int = 0
) -> Optional[int]:
    """Read an optional RAM declaration in bytes.

    Args:
        model: The deployment whose environment contains the declaration.
        strict: Raise for invalid declarations instead of using automatic sizing.
        minimum: The smallest accepted declaration in bytes.

    Returns:
        The declared RAM, or None when absent or invalid in non-strict mode.

    Raises:
        ValueError: Strict mode rejects an invalid or below-minimum declaration.
    """
    value = (getattr(model, "env", None) or {}).get(MODEL_RAM_CLAIM_ENV)
    if value is None:
        return None
    try:
        claim = int(value)
        if claim >= minimum:
            return claim
    except (ValueError, TypeError, OverflowError):
        pass
    if strict:
        raise ValueError(
            f"{MODEL_RAM_CLAIM_ENV} must be an integer of at least "
            f"{minimum} bytes ({minimum / 1024**2:g} MiB)."
        )
    logger.warning("Invalid GPUSTACK_MODEL_RAM_CLAIM; using automatic RAM estimation")
    return None


def get_non_model_cpu_claim(model: "ModelSpecBase") -> Optional[float]:
    """Read an optional non-model CPU declaration in cores.

    Args:
        model: The deployment whose environment contains the declaration.

    Returns:
        The declared CPU cores, or None when absent.

    Raises:
        ValueError: The declaration is not a finite number greater than zero.
    """
    value = (getattr(model, "env", None) or {}).get(MODEL_CPU_CLAIM_ENV)
    if value is None:
        return None
    try:
        claim = float(value)
        if math.isfinite(claim) and claim > 0:
            return claim
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError(
        f"{MODEL_CPU_CLAIM_ENV} must be a finite number greater than zero (cores)."
    )
