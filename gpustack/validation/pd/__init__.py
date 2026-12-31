"""PD deployment validation: roles, pairing, runtime and placement constraints.

``validate_pd_config`` is the admission entry point. Parameter and environment
interpretation is also available to the scheduler, controller and worker from
the corresponding modules without importing the admission dependencies.
"""

from typing import List, Optional, Union, Mapping

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import Model, ModelCreate, ModelSpecBase, ModelUpdate
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.validation.scheduler import skip_legacy_pairing


async def validate_pd_config(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    cluster_id: Optional[int] = None,
    stored: Optional[Model] = None,
    owner_principal_id: Optional[int] = None,
    plan_verified: bool = False,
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
    if not plan_verified and not for_evaluation:
        _validate_legacy_pd_options(effective, stored=stored)
    if not stopping_only and not for_evaluation:
        _validate_dynamo_discovery(effective)
    scope = (
        getattr(stored, 'owner_principal_id', None) if stored else owner_principal_id
    )
    # Evaluation specs already carry a stamped owner; keep it when the caller
    # supplies neither a stored model nor an explicit admission scope.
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


def _validate_dynamo_system_port_env(role_name: str, env: dict) -> None:
    if role_name not in ("prefill", "decode"):
        return
    raw_sys_port = (env.get("DYN_SYSTEM_PORT") or "").strip()
    if not raw_sys_port or "{{" in raw_sys_port:
        return
    try:
        sys_port = int(raw_sys_port)
    except ValueError as exc:
        raise BadRequestException(
            message=(
                f"Dynamo + NIXL DYN_SYSTEM_PORT on role '{role_name}' "
                f"must be an integer in 1..32767; got '{raw_sys_port}'."
            )
        ) from exc
    if not 1 <= sys_port <= 32767:
        raise BadRequestException(
            message=(
                f"Dynamo + NIXL DYN_SYSTEM_PORT on role '{role_name}' "
                f"must be in 1..32767 (Dynamo parses SYSTEM_PORT as i16); "
                f"got {sys_port}."
            )
        )


def _record_dynamo_discovery(
    role_name: str,
    params: list,
    env: dict,
    discovery_by_role: dict,
    etcd_by_role: dict,
    missing: list,
) -> None:
    from gpustack.utils.command import find_last_parameter

    discovery = find_last_parameter(params, ["discovery-backend"]) or "etcd"
    discovery_by_role[role_name] = discovery
    if discovery == "file":
        return
    endpoint = (env.get("ETCD_ENDPOINTS") or "").strip()
    if not endpoint:
        missing.append(role_name)
    else:
        etcd_by_role[role_name] = endpoint


def _validate_dynamo_discovery(model: ModelSpecBase) -> None:
    """Require a shared ETCD_ENDPOINTS for dynamo-nixl unless file discovery is used.

    Strictly scoped to ``PDModeEnum.DYNAMO_NIXL`` so no other backend or PD mode
    is affected.
    """
    from gpustack.schemas.models import PDModeEnum, role_effective_env
    from gpustack.validation.pd.parameters import role_parameters

    disaggregation = model.disaggregation
    if disaggregation is None or disaggregation.mode != PDModeEnum.DYNAMO_NIXL:
        return

    roles = [
        role
        for role in (model.roles or [])
        if role.name in ("prefill", "decode", "router")
    ]
    etcd_by_role = {}
    discovery_by_role = {}
    missing = []
    if not roles:
        _validate_dynamo_system_port_env("prefill", model.env or {})
        _validate_dynamo_system_port_env("decode", model.env or {})
        _record_dynamo_discovery(
            "deployment",
            model.backend_parameters or [],
            model.env or {},
            discovery_by_role,
            etcd_by_role,
            missing,
        )
        if missing:
            raise BadRequestException(
                message=(
                    "Dynamo + NIXL uses etcd discovery by default. Set "
                    "ETCD_ENDPOINTS (e.g. http://etcd:2379) on the deployment "
                    "or switch --discovery-backend to file."
                )
            )
        return

    for role in roles:
        params = role_parameters(role, model.backend_parameters)
        env = role_effective_env(role, model.env) or {}
        _validate_dynamo_system_port_env(role.name, env)
        _record_dynamo_discovery(
            role.name, params, env, discovery_by_role, etcd_by_role, missing
        )

    if "router" not in {role.name for role in roles}:
        _record_dynamo_discovery(
            "router",
            model.backend_parameters or [],
            model.env or {},
            discovery_by_role,
            etcd_by_role,
            missing,
        )

    if len(set(discovery_by_role.values())) > 1:
        raise BadRequestException(
            message=(
                "Dynamo + NIXL roles must use the same --discovery-backend; "
                f"got {discovery_by_role}."
            )
        )
    if missing:
        raise BadRequestException(
            message=(
                "Dynamo + NIXL requires ETCD_ENDPOINTS on role(s) "
                f"{', '.join(missing)} when using etcd discovery (or set "
                "--discovery-backend file for single-node testing)."
            )
        )
    if len(set(etcd_by_role.values())) > 1:
        raise BadRequestException(
            message=(
                "Dynamo + NIXL roles must share the same ETCD_ENDPOINTS; got "
                f"{etcd_by_role}."
            )
        )
