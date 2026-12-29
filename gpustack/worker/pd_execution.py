"""Read the saved execution inputs for a Worker-assigned PD member."""

from gpustack.client import ClientSet
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import ModelInstanceBase, ModelPublic, RoleNameEnum
from gpustack.schemas.models import RoleResources, RoleSpec
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.pd_modes import PDModeRole, PDRouter, PDRouterProtocolEnum
from gpustack.utils.command import safe_split
from gpustack.utils.motor_kv_conductor import (
    KV_CONDUCTOR_CPU,
    KV_CONDUCTOR_MEMORY,
    KV_CONDUCTOR_ROLE,
)
from gpustack.validation.pd.effective import (
    argument_groups,
    role_parameter_rows,
    suppressed_environment,
)


def _freeze_managed_router(router: PDRouter, role: PDResolvedRole) -> None:
    # A compatible backend supplies the program and an optional base command.
    # The recipe supplies defaults to render with live placement variables.
    recipe_flags = {
        flag for flag, _ in argument_groups(role.required_args, tokenized=True) if flag
    }
    if role.command_source == 'role' and role.run_command and not role.entrypoint:
        router.entrypoint = []
    else:
        router.entrypoint = [
            token
            for flag, group in argument_groups(
                role.entrypoint or router.entrypoint, tokenized=True
            )
            if flag not in recipe_flags
            for token in group
        ]
    run_tokens = (
        []
        if router.adapter == 'motor_v1'
        and role.command_source == 'role'
        and role.entrypoint
        else safe_split(role.run_command or "")
    )
    router.connection_args = [
        token
        for flag, group in argument_groups(run_tokens, tokenized=True)
        if flag not in recipe_flags
        for token in group
    ] + role.required_args
    router.tunable_args = []
    router.command = router.entrypoint + router.connection_args
    if not router.command:
        raise ValueError("The bound PD Router has no executable command")
    router.image = role.pull_reference or router.image
    router.health_path = role.health_check_path or router.health_path
    router.env = {**router.env, **role.env}


def _synthesize_managed_router(roles: list[RoleSpec], plan) -> None:
    if (
        RoleNameEnum.ROUTER.value not in plan.roles
        or plan.mode_spec.router is None
        or plan.mode_spec.router.protocol == PDRouterProtocolEnum.USER_PROVIDED
        or any(role.name == RoleNameEnum.ROUTER.value for role in roles)
    ):
        return
    roles.append(
        RoleSpec(
            name=RoleNameEnum.ROUTER.value,
            replicas=1,
            resources=plan.roles[RoleNameEnum.ROUTER.value].resources,
        )
    )


def _synthesize_kv_conductor(
    projected: ModelPublic, roles: list[RoleSpec], plan
) -> None:
    if KV_CONDUCTOR_ROLE not in plan.roles:
        return
    conductor = next((role for role in roles if role.name == KV_CONDUCTOR_ROLE), None)
    managed_motor_events = (
        plan.mode_spec.router is not None
        and plan.mode_spec.router.adapter == 'motor_v1'
        and 'kv_event_routing' in plan.features
    )
    custom_motor = (
        plan.mode == 'custom'
        and 'router' in plan.roles
        and plan.roles['router'].backend == 'MindIE-Motor'
    )
    if not (managed_motor_events or custom_motor):
        raise ValueError('KV Conductor requires a bound Motor KV Events plan')
    projected._configured_kv_conductor = conductor is not None
    if conductor is None:
        conductor = RoleSpec(name=KV_CONDUCTOR_ROLE, replicas=1, dependencies=[])
        roles.append(conductor)
    elif conductor.replicas != 1 or conductor.dependencies:
        raise ValueError('The bound KV Conductor must be one independent role')
    conductor.resources = plan.roles[KV_CONDUCTOR_ROLE].resources or RoleResources(
        cpu=KV_CONDUCTOR_CPU, memory=KV_CONDUCTOR_MEMORY
    )
    for role in roles:
        if role.name in (RoleNameEnum.PREFILL, RoleNameEnum.DECODE):
            role.dependencies = list(
                dict.fromkeys([*(role.dependencies or []), KV_CONDUCTOR_ROLE])
            )


def project_pd_execution_model(
    model: ModelPublic, config: PDExecutionConfig
) -> ModelPublic:
    """Combine live resource identity with the deployment's saved launch settings."""
    plan = config.plan
    # Historical revision snapshots created before volume_mounts existed omit
    # the field; default it to None so frozen executions do not inherit live mounts.
    spec = {"volume_mounts": None, **config.spec}
    projected = ModelPublic.model_validate({**model.model_dump(), **spec})
    if (
        projected.disaggregation is None
        or projected.disaggregation.mode.value != plan.mode
        or plan.mode_spec.name != plan.mode
    ):
        raise ValueError("The bound PD recipe differs from the saved deployment mode")
    # Admission policy belongs to the next placement, independently of the
    # frozen launch recipe. The Worker follows the resulting instance decision.
    projected.scheduler_validation = model.scheduler_validation
    preferences = {role.name: role.scheduler_validation for role in model.roles or []}
    roles = list(projected.roles or [])
    for role in roles:
        role.scheduler_validation = preferences.get(role.name)
    _synthesize_managed_router(roles, plan)
    _synthesize_kv_conductor(projected, roles, plan)
    projected.roles = roles
    if {role.name for role in roles} != set(plan.roles):
        raise ValueError(
            "The bound PD recipe does not cover the saved deployment roles"
        )

    mode = plan.mode_spec.model_copy(deep=True)
    for role in roles:
        executable = plan.roles[role.name]
        declaration = (
            mode.router if role.name == RoleNameEnum.ROUTER else mode.role(role.name)
        )
        if declaration is None and mode.name == "custom" and executable.ports:
            declaration = mode.roles[role.name] = PDModeRole()
        if declaration is not None:
            declaration.ports = executable.ports
            for key in suppressed_environment(role):
                declaration.env.pop(key, None)
        if role.name == RoleNameEnum.ROUTER and mode.router is not None:
            projected._frozen_pd_router = executable
            if mode.router.protocol != PDRouterProtocolEnum.USER_PROVIDED:
                _freeze_managed_router(mode.router, executable)

        role.backend = executable.backend
        role.backend_version = executable.backend_version
        role.image_name = executable.pull_reference
        role.run_command = executable.run_command
        role.backend_parameters = role_parameter_rows(executable.backend_parameters)
        role.env = executable.env
        role.env_mode = "replace"

    projected._frozen_pd_mode = mode
    projected._frozen_pd_engine_roles = {
        name: role for name, role in plan.roles.items() if role.backend_family
    }
    projected._frozen_pd_entrypoints = {
        name: role.entrypoint for name, role in plan.roles.items()
    }
    projected._frozen_pd_role_platforms = {
        name: role.artifact.platform
        for name, role in plan.roles.items()
        if role.artifact and role.artifact.platform
    }
    projected._frozen_pd_runner_roles = {
        name: role for name, role in plan.roles.items() if role.image_source == "runner"
    }
    return projected


def read_model_for_instance(
    clientset: ClientSet, instance: ModelInstanceBase, *, use_cache: bool = True
) -> ModelPublic:
    revision_id = getattr(instance, "pd_revision_id", None)
    model = clientset.models.get(id=instance.model_id, use_cache=use_cache)
    if revision_id is None:
        return model
    config = clientset.model_instances.get_pd_execution_config(id=instance.id)
    return project_pd_execution_model(model, config)
