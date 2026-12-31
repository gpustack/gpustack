"""PD deployment validation: roles, pairing, runtime and placement constraints.

``validate_pd_config`` is the admission entry point. Parameter and environment
interpretation is also available to the scheduler, controller and worker from
the corresponding modules without importing the admission dependencies.
"""

import logging
from typing import Any, List, Optional, Union, Mapping

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import Model, ModelCreate, ModelSpecBase, ModelUpdate
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.validation.pd.common import OWNER_SCOPE_UNSET, pd_catalog_owner
from gpustack.validation.scheduler import skip_legacy_pairing

logger = logging.getLogger(__name__)


async def validate_pd_config(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    cluster_id: Optional[int] = None,
    stored: Optional[Model] = None,
    owner_principal_id: Any = OWNER_SCOPE_UNSET,
    plan_verified: bool = False,
    pd_plan=None,
    for_evaluation: bool = False,
    skip_runtime_availability: bool = False,
    stopping_only: bool = False,
    validation_warnings: Optional[List[str]] = None,
) -> None:
    """Validate the effective PD configuration before accepting a deployment.

    Args:
        session: The database session for cluster eligibility checks.
        model_in: The submitted deployment specification.
        cluster_id: The cluster selected by the caller.
        stored: The stored deployment supplying omitted update fields.
        owner_principal_id: The deployment owner when there is no stored row.
        plan_verified: Set only after the server has verified the execution plan
            for the effective deployment. This skips the legacy PD option and
            runtime compatibility checks.
        pd_plan: The confirmed or saved launch plan used for per-role widths.
        for_evaluation: The read-only resource check can run before a plan is confirmed.
        validation_warnings: Receives waived compatibility checks for the preview.
        skip_runtime_availability: Skip live cluster accelerator availability checks
            when stopping or pausing an existing deployment without changing its PD mode.
        stopping_only: An unchanged deployment is being stopped or paused.
    """
    from gpustack.validation.pd.pairing import validate_role_pairing
    from gpustack.validation.pd.placement import validate_gather_layer
    from gpustack.validation.pd.roles import validate_roles
    from gpustack.validation.pd.runtime import (
        resolve_pairing_model_config,
        validate_pd_mode_runtime,
    )

    from gpustack.validation.pd.common import effective_model_spec
    from gpustack.utils.pd_router_launch import resolve_router_launch
    from gpustack.schemas.models import find_role
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.schemas.pd_modes import PDRouterProtocolEnum

    effective = effective_model_spec(model_in, stored)
    scope = pd_catalog_owner(effective, owner_principal_id, stored=stored)
    if not plan_verified and not for_evaluation:
        _validate_legacy_pd_options(effective, stored=stored)
        if not skip_runtime_availability:
            await _refuse_a_legacy_router_that_cannot_start(
                session, effective, cluster_id=cluster_id, owner=scope, stored=stored
            )
    if scope is not None:
        effective = effective.model_copy(update={'owner_principal_id': scope})
    validate_roles(
        model_in,
        stored=stored,
        backend_families=backend_families,
    )
    if effective.disaggregation and find_role(effective, 'router'):
        mode = get_pd_mode(effective.disaggregation.mode.value)
        has_default = bool(
            mode
            and mode.router
            and mode.router.protocol != PDRouterProtocolEnum.USER_PROVIDED
        )
        if not has_default:
            launch = resolve_router_launch(effective)
            if not (launch.command or launch.entrypoint):
                raise BadRequestException(
                    message="Router requires a command or entrypoint from its role."
                )
    skip_evaluation = skip_legacy_pairing(effective)
    config = (
        None
        if skip_evaluation or stopping_only
        else await resolve_pairing_model_config(
            model_in, stored=stored, backend_families=backend_families
        )
    )
    validate_role_pairing(
        model_in,
        stored=stored,
        pretrained_config=config,
        skip_compatibility=skip_evaluation,
        stopping_only=stopping_only,
        warnings=validation_warnings,
        backend_families=backend_families,
    )
    unchanged_pd_mode = stored is not None and getattr(
        stored.disaggregation, "mode", None
    ) == getattr(effective.disaggregation, "mode", None)
    if not (
        should_skip_model_evaluation(effective.env)
        or plan_verified
        or (skip_runtime_availability and unchanged_pd_mode)
    ):
        await validate_pd_mode_runtime(
            session,
            model_in,
            cluster_id=cluster_id,
            stored=stored,
            backend_families=backend_families,
        )
    await validate_gather_layer(
        session,
        model_in,
        cluster_id=cluster_id,
        stored=stored,
        backend_families=backend_families,
        owner_principal_id=scope,
        pd_plan=pd_plan,
    )


_SGLANG_GATEWAY = 'SGLang Model Gateway'
_SGLANG_GATEWAY_ENTRYPOINT = ['python3', '-m', 'sglang_router.launch_router']


async def _refuse_a_legacy_router_that_cannot_start(
    session: AsyncSession,
    model: ModelSpecBase,
    *,
    cluster_id: Optional[int],
    owner: Optional[int],
    stored: Optional[Model],
) -> None:
    """Refuse a deployment without a plan whose Router would exit at start.

    Without a plan the Router is the one its mode names. For the SGLang modes
    that is the Python SGLang Model Gateway, run from the engine's Runner, and
    a catalog Runner that does not list it does not ship it: the SGLang 1.0.0
    Runners carry only the native sgl-router. Resolving the deployment with the
    Gateway as its Router says exactly that. Anything the resolution cannot
    tell is let through.
    """
    from gpustack.schemas.models import find_role
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.server.pd.mode_resolver import load_pd_deployment_resolution

    disaggregation = model.disaggregation
    router = find_role(model, 'router')
    if disaggregation is None or router is None or owner is None:
        return
    mode = get_pd_mode(disaggregation.mode.value)
    if (
        mode is None
        or mode.router is None
        or mode.router.entrypoint != _SGLANG_GATEWAY_ENTRYPOINT
        or router.backend
        or router.image_name
        or (router.run_command or '').strip()
    ):
        return
    probe = model.model_copy(deep=True)
    find_role(probe, 'router').backend = _SGLANG_GATEWAY
    if cluster_id is None:
        cluster_id = getattr(model, 'cluster_id', None)
    if cluster_id is None and stored is not None:
        cluster_id = getattr(stored, 'cluster_id', None)
    try:
        resolution = await load_pd_deployment_resolution(
            session,
            probe,
            owner_principal_id=owner,
            cluster_id=cluster_id,
            stored=stored,
            skip_remote_probes=True,
            compute_available_features=False,
        )
    except Exception:
        logger.debug(
            "Could not check whether the Router of deployment %s can start",
            model.name,
            exc_info=True,
        )
        return
    if any(reason.code == 'sglang_gateway_missing' for reason in resolution.reasons):
        raise BadRequestException(
            message=(
                "The engine image does not include the SGLang Model Gateway this "
                "deployment's Router runs without an execution plan. Call POST "
                "/v2/pd-deployments/resolve first, then submit the deployment "
                "with its pd_plan_commit."
            )
        )


def _validate_legacy_pd_options(
    model: ModelSpecBase, *, stored: Optional[Model] = None
) -> None:
    from gpustack.schemas.inference_backend import is_built_in_pd_router
    from gpustack.schemas.models import find_role
    from gpustack.utils.pd_router_launch import is_native_vllm_router_selection

    disaggregation = model.disaggregation
    if disaggregation is None:
        return
    for name, selected in (
        ("E/P/D", disaggregation.topology == "epd"),
        ("Enabling PD recipe features", bool(disaggregation.features)),
    ):
        if selected:
            raise BadRequestException(
                message=f"{name} requires a versioned execution plan."
            )
    for role in model.roles or []:
        if role.name == "router":
            previous = find_role(stored, "router") if stored else None
            fields = ("backend", "backend_version", "image_name", "run_command")
            unchanged = previous is not None and all(
                getattr(previous, field) == getattr(role, field) for field in fields
            )
            if not unchanged:
                if role.backend == "sgl-router":
                    raise BadRequestException(
                        message="Selecting sgl-router requires a versioned execution plan."
                    )
                if is_native_vllm_router_selection(role):
                    raise BadRequestException(
                        message="Selecting standalone vLLM Router requires a versioned execution plan."
                    )
                if is_built_in_pd_router(role.backend):
                    raise BadRequestException(
                        message=f"Selecting {role.backend} requires a versioned execution plan."
                    )
        suppressions = role.default_suppressions
        if suppressions and (suppressions.backend_parameters or suppressions.env):
            raise BadRequestException(
                message=f"Suppressing defaults for '{role.name}' requires a versioned execution plan."
            )
