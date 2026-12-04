"""Resolve model metadata and validate accelerator eligibility for PD modes."""

import logging
from typing import Any, Optional, Union, Mapping

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelCreate,
    ModelSpecBase,
    ModelUpdate,
    get_backend_family,
    find_role,
)
from gpustack.server.cluster_accelerators import cluster_vendors
from gpustack.server.pd_mode_catalog import get_pd_mode
from gpustack.server.pd_mode_resolver import resolve_pd_mode
from gpustack.validation.pd.common import (
    effective_model_spec,
    model_field,
    pairing_metadata_model,
)
from gpustack.validation.pd.environment import environment_pairing_needs_config
from gpustack.validation.pd.pairing import one_sided_mtp_role

logger = logging.getLogger(__name__)


async def resolve_pairing_model_config(
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    stored: Optional[Model] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> Optional[Any]:
    """Resolve model-dependent PD factors only when the spec needs metadata.

    Args:
        model_in: The submitted deployment specification.
        stored: The stored deployment supplying omitted update fields.

    Returns:
        The source configuration, or None when it is unavailable or unnecessary.
    """
    if one_sided_mtp_role(
        model_in, stored
    ) is None and not environment_pairing_needs_config(
        model_in, stored=stored, backend_families=backend_families
    ):
        return
    from gpustack.scheduler.calculator import get_pretrained_config_with_workers

    # A sparse update may inherit source, role and runtime fields from storage.
    effective = effective_model_spec(model_in, stored)
    family = get_backend_family(
        effective, backend_families, find_role(effective, "prefill")
    )
    projected = pairing_metadata_model(effective)
    try:
        config = await get_pretrained_config_with_workers(
            projected, backend_family=family
        )
    except Exception:
        # An offline or worker-only source cannot justify a compatibility refusal.
        logger.debug("Model configuration unavailable for PD pairing")
        return
    return config


async def validate_pd_mode_runtime(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    cluster_id: Optional[int] = None,
    stored: Optional[Model] = None,
) -> None:
    """Reject a pd mode no accelerator in the cluster can run.

    Every built-in recipe is accelerator-specific: `vllm-ascend-mooncake`
    injects an Ascend-only connector plus HCCL variables, and the NVIDIA
    recipes inject connectors no other runtime can read. Injecting one into
    the wrong accelerator fails inside the connector rather than at submit
    time. `PDModeRuntimeFilter` also drops the mismatched workers during
    scheduling; this check exists so the answer is a readable refusal instead
    of an empty candidate list.

    `custom` is never rejected -- it declares no `gpu_filters`, so an
    unsupported engine × accelerator pair means "no built-in recipe", never
    "no PD".

    Shares `resolve_pd_mode` with the resolve endpoint the form reads, so the
    API cannot refuse a combination the form just told the user was fine.

    Accelerator-less clusters are left to scheduling: a cluster whose workers
    have not reported devices yet must not be judged as unable to run
    anything.
    """
    disaggregation = model_field(model_in, stored, "disaggregation")
    if not disaggregation:
        return

    mode_name = disaggregation.mode.value
    mode = get_pd_mode(mode_name)
    if mode is None or mode.gpu_filters is None or not mode.gpu_filters.vendor:
        return

    effective_cluster_id = cluster_id or getattr(model_in, "cluster_id", None)
    vendors = await cluster_vendors(session, effective_cluster_id)
    if not vendors:
        return

    effective = effective_model_spec(model_in, stored)
    engines = [
        role
        for role in (model_field(model_in, stored, "roles") or [])
        if role.name in ("prefill", "decode")
    ]
    backends = (
        {get_backend_family(effective, backend_families, role) for role in engines}
        if engines
        else {get_backend_family(effective, backend_families)}
    )
    # Custom images retain the selected recipe's connector contract; only
    # known engine identities can disprove that contract before launch.
    backends.discard(BackendEnum.CUSTOM.value)
    # With no known engine identity, validate the recipe's accelerator
    # requirements without selecting an engine on the custom image's behalf.
    for backend in sorted(backends) or [None]:
        resolution = resolve_pd_mode(
            backend.value if isinstance(backend, BackendEnum) else backend,
            vendors,
            vendor=getattr(disaggregation, "vendor", None),
        )
        verdict = next(
            (option for option in resolution.options if option.name == mode_name), None
        )
        if verdict is not None and not verdict.eligible:
            raise BadRequestException(
                message=(
                    f"pd mode '{mode_name}' cannot run here: "
                    f"{verdict.ineligible_reason}"
                )
            )
