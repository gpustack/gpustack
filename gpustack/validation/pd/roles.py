"""Validate PD role graphs and mode-specific deployment constraints."""

from math import isfinite
from typing import List, Mapping, Optional, Union

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.inference_backend import (
    is_built_in_pd_router,
    is_sglang_router_family,
)
from gpustack.schemas.models import (
    PD_BACKENDS,
    BackendEnum,
    DisaggregationSpec,
    GPUSelector,
    Model,
    ModelCreate,
    ModelSpecBase,
    ModelUpdate,
    PDModeEnum,
    RoleNameEnum,
    find_role,
    get_backend,
    get_backend_family,
    role_backend_field,
    role_effective_model,
)
from gpustack.server.pd.mode_catalog import get_pd_mode, load_pd_mode_catalog
from gpustack.schemas.pd_modes import PDRouterProtocolEnum
from gpustack.utils.pd_router_command import (
    IGW_POLICY_MODES,
    igw_stage_policy_values,
    is_router_command_template,
    references_router_peers,
    router_environment,
    uses_vllm_igw_policy,
    validate_router_command_template,
)
from gpustack.utils.command import (
    find_last_int_parameter,
    find_last_parameter,
    flatten_to_argv,
    safe_split,
)
from gpustack.utils.context_length import vllm_placement_arguments
from gpustack.utils.vllm_topology import (
    ValidatedTopology,
    validate_managed_lb_parameters,
    vllm_lb_mode,
)
from gpustack.validation.pd.common import (
    effective_model_spec,
    model_field,
    validation_role_model,
)


def validate_roles(  # noqa: C901
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    stored: Optional[Model] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> None:
    """Validate role structure and mode-specific constraints on the merged spec.

    A sparse update must still satisfy the rules for stored roles. This check
    reads effective fields without changing what the request persists.

    Args:
        model_in: The submitted deployment specification.
        stored: The stored deployment supplying omitted update fields.
    """

    def field(name: str):
        return model_field(model_in, stored, name)

    roles = field("roles")
    disaggregation = field("disaggregation")

    if is_built_in_pd_router(field("backend")):
        raise BadRequestException(
            message="A built-in Router can only be used in the Router role."
        )

    if not roles:
        if disaggregation is not None:
            raise BadRequestException(
                message="disaggregation requires roles: declare a prefill and a decode role."
            )
        return

    names = [role.name for role in roles]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise BadRequestException(
            message=f"Duplicate role name(s): {', '.join(sorted(duplicates))}."
        )

    allowed = {item.value for item in RoleNameEnum}
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise BadRequestException(
            message=(
                f"Unsupported role name(s): {', '.join(unknown)}. "
                f"Supported roles are {', '.join(sorted(allowed))}."
            )
        )

    mode = get_pd_mode(disaggregation.mode.value) if disaggregation else None
    managed_router = bool(
        mode
        and mode.router
        and mode.router.protocol != PDRouterProtocolEnum.USER_PROVIDED
    )
    effective = effective_model_spec(model_in, stored)
    from gpustack.utils.pd_router_launch import resolve_router_launch

    launch = resolve_router_launch(effective)
    _validate_kv_conductor_role(effective)
    _validate_epd_roles(effective, backend_families=backend_families)
    _reject_top_level_gpu_selector(effective, stored=stored)
    _reject_count_only_gpu_selectors(effective, stored=stored)
    for role in roles:
        if role.name == RoleNameEnum.KV_CONDUCTOR:
            continue
        if role.name != RoleNameEnum.ROUTER and is_built_in_pd_router(role.backend):
            raise BadRequestException(
                message=f"Role '{role.name}' cannot use a built-in Router as its engine."
            )
        if is_sglang_router_family(role.backend) and role.backend_version:
            raise BadRequestException(
                message="Select a concrete SGLang Router program to pin its version."
            )
        command = (
            launch.command
            if role.name == RoleNameEnum.ROUTER.value
            else role_backend_field(role, "run_command", field("run_command"))
        )
        env = (
            router_environment(
                effective,
                {
                    **(
                        mode.router.env
                        if mode and mode.router and not launch.uses_backend_command
                        else {}
                    ),
                    **launch.env,
                },
            )
            if role.name == RoleNameEnum.ROUTER.value
            else role.env
        )
        if is_router_command_template(command):
            if role.name != RoleNameEnum.ROUTER.value:
                if "{%" in command or references_router_peers(command):
                    raise BadRequestException(
                        message="Peer command templates require a Router role."
                    )
            else:
                try:
                    validate_router_command_template(command, env=env)
                except ValueError as exc:
                    raise BadRequestException(message=str(exc)) from exc
        if role.image_name and role.backend_version:
            raise BadRequestException(
                message=(
                    f"Role '{role.name}' cannot set both a custom image "
                    "and a backend version."
                )
            )
        command_optional = role.name == RoleNameEnum.ROUTER.value and managed_router
        if role.backend == BackendEnum.CUSTOM and (
            not (role.image_name and role.image_name.strip())
            or (not command_optional and not (command and command.strip()))
        ):
            required = "image" if command_optional else "image and command"
            raise BadRequestException(
                message=f"Role '{role.name}' with Custom backend requires {required}."
            )
        if (
            disaggregation is not None
            and disaggregation.mode == PDModeEnum.CUSTOM
            and role.name == RoleNameEnum.ROUTER.value
            and role.backend == "MindIE-Motor"
            and not (role.image_name and role.image_name.strip())
        ):
            raise BadRequestException(
                message=(
                    "Role 'router' with MindIE-Motor in custom transport "
                    "requires an image."
                )
            )
        if role.name == RoleNameEnum.ROUTER.value and role.replicas != 1:
            raise BadRequestException(
                message="The router role runs exactly one replica."
            )
        # Refused rather than ignored. Prefill and decode get CPU and memory
        # from sizing — the weights and the parallelism decide them — so a
        # hand-written value here would be a second source for the same number
        # that silently disagrees with the estimate.
        if role.resources is not None and role.name != RoleNameEnum.ROUTER.value:
            raise BadRequestException(
                message=(
                    f"Role '{role.name}' cannot declare CPU or memory: only the "
                    "router does, because it holds no weights. Every other "
                    "role's footprint is derived from the model."
                )
            )
        # The router registers each member under the base model's name, so
        # a role-level adapter cannot be addressed through its member table.
        if role.lora_list:
            raise BadRequestException(
                message=(
                    f"Role '{role.name}' cannot declare LoRA adapters: a "
                    "multi-role deployment is reached through its router, and "
                    "the router's member table is indexed by served-model "
                    "name, so an adapter name attached to one role never "
                    "resolves to that role. Declare lora_list on the model "
                    "instead, or deploy the adapters as their own model."
                )
            )
        if role.resources is not None:
            cpu = role.resources.cpu
            if cpu is not None and (not isfinite(cpu) or cpu <= 0):
                raise BadRequestException(
                    message="The router's CPU request must be finite and greater than zero."
                )
            if role.resources.memory is not None and role.resources.memory <= 0:
                raise BadRequestException(
                    message="The router's memory request must be greater than zero."
                )

    # `dependencies` is a start order, so a cycle is a deployment that never
    # starts. Reject it here rather than letting the controller spin.
    known = set(names)
    graph = {role.name: list(role.dependencies or []) for role in roles}
    for name, deps in graph.items():
        for dep in deps:
            if dep not in known:
                raise BadRequestException(
                    message=f"Role '{name}' depends on '{dep}', which is not declared."
                )
            if dep == name:
                raise BadRequestException(
                    message=f"Role '{name}' cannot depend on itself."
                )
    visiting: set = set()
    done: set = set()

    def _walk(name: str) -> None:
        if name in done:
            return
        if name in visiting:
            raise BadRequestException(
                message=f"Role dependencies form a cycle through '{name}'."
            )
        visiting.add(name)
        for dep in graph.get(name, []):
            _walk(dep)
        visiting.discard(name)
        done.add(name)

    for name in graph:
        _walk(name)

    # `roles[].replicas` is the only scaling truth, so a model-level count
    # above one would be a second one. Refuse instead of quietly reading it as
    # a multiplier — an implicit mode switch is exactly what makes a
    # deployment stop matching its own spec.
    if field("replicas") not in (0, 1):
        raise BadRequestException(
            message=(
                "A model with roles uses replicas as an on/off switch (0 or 1). "
                "Scale a disaggregated deployment through roles[].replicas."
            )
        )

    # The scaling scheduler writes `model.replicas` directly, without passing
    # through this validation, so a window rule holding 3 would break the
    # deployment at its next tick rather than at submit time.
    schedule = field("scaling_schedule")
    if schedule and schedule.enabled:
        raise BadRequestException(
            message="Scheduled scaling is not supported for a model with roles."
        )

    if disaggregation is None:
        return

    counts = {name: names.count(name) for name in allowed}
    if counts[RoleNameEnum.PREFILL.value] != 1:
        raise BadRequestException(
            message="A disaggregated model needs exactly one prefill role."
        )
    if counts[RoleNameEnum.DECODE.value] != 1:
        raise BadRequestException(
            message="A disaggregated model needs exactly one decode role."
        )
    if counts[RoleNameEnum.ROUTER.value] > 1:
        raise BadRequestException(
            message="A disaggregated model has at most one router."
        )

    _reject_igw_stage_policy_overrides(effective, stored)
    _reject_lora_under_disaggregation(field)
    _reject_an_engine_that_cannot_be_disaggregated(
        effective, roles, backend_families=backend_families
    )
    _reject_cache_under_a_hand_written_mode(field, roles, disaggregation)
    _reject_a_policy_the_mode_cannot_apply(disaggregation)
    launch_fields = ("backend", "backend_parameters", "disaggregation")
    changed = stored is None or any(
        field(name) != getattr(stored, name) for name in launch_fields
    )
    previous = {role.name: role for role in (stored.roles or [])} if stored else {}
    for role in roles:
        old = previous.get(role.name)
        role_changed = old is None or (role.backend, role.backend_parameters) != (
            old.backend,
            old.backend_parameters,
        )
        if role.name in ("prefill", "decode") and (changed or role_changed):
            validate_external_pd_membership(
                disaggregation.mode.value,
                get_backend_family(effective, backend_families, role),
                (
                    role.backend_parameters
                    if role.backend_parameters is not None
                    else field("backend_parameters")
                ),
            )
    if not launch.command:
        _reject_static_hybrid_local_dp(
            effective, roles, disaggregation, backend_families=backend_families
        )

    # A recipe injects one engine's connector configuration into every role,
    # so a role on a different engine would receive settings it cannot read.
    #
    # Read off the recipe rather than a table restating it. The catalog is
    # already loaded by the time this line runs -- the two rejections above
    # resolve the same mode -- so the second source of truth was buying a
    # dict lookup and owing a start-up assertion that the two still agreed.
    permitted = list(mode.backends) if mode else []
    if permitted:
        for role in roles:
            if (
                role.name in (RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR)
                or role.backend == BackendEnum.CUSTOM
            ):
                continue
            if get_backend_family(effective, backend_families, role) not in permitted:
                role_backend = get_backend(effective, role)
                raise BadRequestException(
                    message=(
                        f"Role '{role.name}' runs backend '{role_backend}', which "
                        f"pd mode '{disaggregation.mode.value}' cannot configure "
                        f"(it targets {', '.join(permitted)}). Mixing engines "
                        f"across roles requires pd mode 'custom', where the "
                        f"connection parameters are yours to supply."
                    )
                )


EPD_ENGINE_ROLES = ("encoder", "prefill", "decode")


def _validate_kv_conductor_role(model: ModelSpecBase) -> None:
    role = find_role(model, RoleNameEnum.KV_CONDUCTOR)
    if role is None:
        return
    disaggregation = model.disaggregation
    router = find_role(model, RoleNameEnum.ROUTER)
    managed_motor_events = (
        disaggregation is not None
        and disaggregation.mode == PDModeEnum.VLLM_ASCEND_MOONCAKE
        and disaggregation.topology != "epd"
        and "kv_event_routing" in disaggregation.features
        and router is not None
        and router.backend == "MindIE-Motor"
    )
    custom_motor = (
        disaggregation is not None
        and disaggregation.mode == PDModeEnum.CUSTOM
        and router is not None
        and router.backend == "MindIE-Motor"
    )
    if not (managed_motor_events or custom_motor):
        raise BadRequestException(
            message=(
                "KV Conductor requires MindIE-Motor KV Event Routing "
                "with Ascend Mooncake P/D, or custom transport with MindIE-Motor."
            )
        )
    if role.replicas != 1:
        raise BadRequestException(message="KV Conductor runs exactly one replica.")
    if role.dependencies:
        raise BadRequestException(message="KV Conductor starts before its peer roles.")
    if role.backend_version:
        raise BadRequestException(
            message=(
                "KV Conductor inherits its version from MindIE-Motor "
                "and cannot set backend_version."
            )
        )
    if role.image_name is not None and not role.image_name.strip():
        raise BadRequestException(message="KV Conductor image_name cannot be blank.")
    if role.backend is not None and (
        role.backend != BackendEnum.CUSTOM
        or not (role.image_name and role.image_name.strip())
    ):
        raise BadRequestException(
            message=(
                "KV Conductor inherits its backend from MindIE-Motor; "
                "omit backend or use Custom with image_name."
            )
        )
    if (
        role.gpu_selector is not None
        or role.gpu_type_selector is not None
        or role.extended_kv_cache is not None
        or role.speculative_config is not None
        or role.lora_list
    ):
        raise BadRequestException(
            message="KV Conductor is CPU-only and cannot use GPU or model engine settings."
        )
    if role.resources and (
        (
            role.resources.cpu is not None
            and not (isfinite(role.resources.cpu) and role.resources.cpu > 0)
        )
        or (role.resources.memory is not None and role.resources.memory <= 0)
    ):
        raise BadRequestException(
            message="KV Conductor CPU and memory requests must be greater than zero."
        )


def _validate_epd_roles(
    model: ModelSpecBase,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> None:
    encoder = find_role(model, RoleNameEnum.ENCODER)
    disaggregation = model.disaggregation
    if disaggregation is None or disaggregation.topology != "epd":
        if encoder is not None:
            raise BadRequestException(message="Encoder requires E/P/D topology.")
        return
    mode_name = disaggregation.mode.value
    catalog = load_pd_mode_catalog()
    if not any(
        recipe.topology == "epd" for recipe in catalog.recipes.get(mode_name, ())
    ):
        raise BadRequestException(
            message=f"Transport '{mode_name}' has no E/P/D recipe."
        )
    backends = catalog.mode(mode_name).backends
    if encoder is None:
        raise BadRequestException(message="E/P/D needs exactly one Encoder role.")
    if find_role(model, RoleNameEnum.ROUTER) is None:
        raise BadRequestException(message="E/P/D requires a Router role.")
    for role in model.roles or []:
        if role.name in (RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR):
            continue
        effective = role_effective_model(model, role.name)
        role_family = get_backend_family(model, backend_families, role)
        if backends and role_family not in backends:
            raise BadRequestException(
                message=(
                    f"{role.name.capitalize()} requires one of "
                    f"{', '.join(backends)} for E/P/D."
                )
            )
        if role.name == RoleNameEnum.ENCODER and (
            (effective.extended_kv_cache and effective.extended_kv_cache.enabled)
            or (effective.speculative_config and effective.speculative_config.enabled)
        ):
            raise BadRequestException(
                message="Encoder does not accept extended KV cache or speculative decoding."
            )


def _normalized_gpu_selector(
    selector: Optional[GPUSelector],
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], Optional[int]]:
    if selector is None:
        return ((), (), None)
    return (
        tuple(selector.gpu_ids or ()),
        tuple(sorted((selector.label_selector or {}).items())),
        selector.gpus_per_replica,
    )


def _has_gpu_selector_value(selector: Optional[GPUSelector]) -> bool:
    return _normalized_gpu_selector(selector) != ((), (), None)


def _reject_top_level_gpu_selector(
    effective: ModelSpecBase,
    *,
    stored: Optional[Model] = None,
) -> None:
    """Reject top-level gpu_selector on PD / role-bearing deployments.

    GPU selection for role-bearing deployments belongs on each engine role
    (`roles[].gpu_selector`), matching the deployment UI. An unchanged legacy
    top-level selector echoed from an existing role-bearing row is allowed so
    unrelated updates (start, stop, role scaling, env edits) are not blocked.
    """
    if not _has_gpu_selector_value(effective.gpu_selector):
        return
    if (
        stored is not None
        and bool(stored.roles)
        and _has_gpu_selector_value(stored.gpu_selector)
        and _normalized_gpu_selector(effective.gpu_selector)
        == _normalized_gpu_selector(stored.gpu_selector)
    ):
        return
    raise BadRequestException(
        message=(
            "PD deployments do not support top-level gpu_selector. "
            "Configure gpu_selector on each engine role "
            "(roles[].gpu_selector) instead."
        )
    )


def _reject_count_only_gpu_selectors(
    effective: ModelSpecBase,
    *,
    stored: Optional[Model] = None,
) -> None:
    """Reject role gpu_selectors that set gpus_per_replica without gpu_ids.

    An unchanged selector echoed from a stored row is allowed so unrelated
    updates (start, stop, role scaling, env edits) on existing records are not
    blocked.
    """
    for role in effective.roles or []:
        if role.name == RoleNameEnum.KV_CONDUCTOR:
            continue
        if (
            role.gpu_selector is None
            or role.gpu_selector.gpu_ids
            or role.gpu_selector.label_selector
            or role.gpu_selector.gpus_per_replica is None
            or role.gpu_type_selector is not None
            or effective.gpu_type_selector is not None
        ):
            continue
        previous_role = find_role(stored, role.name) if stored else None
        if (
            previous_role is not None
            and previous_role.gpu_selector is not None
            and not previous_role.gpu_selector.gpu_ids
            and not previous_role.gpu_selector.label_selector
            and previous_role.gpu_selector.gpus_per_replica
            == role.gpu_selector.gpus_per_replica
        ):
            continue
        raise BadRequestException(
            message=(
                f"Role '{role.name}': gpu_selector.gpus_per_replica requires "
                "gpu_selector.gpu_ids or gpu_selector.label_selector. "
                "Omit gpu_selector for automatic scheduling."
            )
        )


def _reject_static_hybrid_local_dp(
    model,
    roles,
    disaggregation,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> None:
    """Reject known API scopes that one static Mooncake DP setting cannot express."""
    if disaggregation.mode != PDModeEnum.VLLM_MOONCAKE:
        return
    router = next((role for role in roles if role.name == "router"), None)
    if router is not None and router.run_command:
        return
    validate_static_hybrid_local_dp(
        {
            role.name: vllm_placement_arguments(
                validation_role_model(model, role.name), role=role.name
            )
            for role in roles
            if role.name in ("prefill", "decode")
            and get_backend_family(model, backend_families, role) == BackendEnum.VLLM
        }
    )


def validate_static_hybrid_local_dp(arguments: Mapping[str, List[str]]) -> None:
    """Validate tokenized engine commands for a static CUDA Mooncake router."""
    sizes, hybrid = set(), False
    for role, parameters in arguments.items():
        try:
            mode = vllm_lb_mode(parameters, tokenized=True)
        except ValueError as exc:
            raise BadRequestException(message=str(exc)) from exc
        if mode == "hybrid":
            hybrid = True
            names = ["data-parallel-size-local", "dpl"]
        elif mode == "internal":
            names = ["data-parallel-size", "dp"]
        else:
            sizes.add(1)
            continue
        size = find_last_int_parameter(parameters, names, tokenized=True)
        if find_last_parameter(parameters, names, tokenized=True) is not None and (
            size is None or size <= 0
        ):
            raise BadRequestException(
                message=f"Role {role} --{names[0]} must be a positive integer."
            )
        if size is not None:
            sizes.add(size)
    if hybrid and len(sizes) > 1:
        raise BadRequestException(
            message="CUDA Mooncake shared APIs must have the same local DP size; "
            "the static router has only one --intra-node-data-parallel-size."
        )


def validate_external_pd_membership(
    mode_name: str, backend: Optional[str], parameters: Optional[List[str]]
) -> None:
    """Reject PD combinations without a managed connector launch path."""
    if backend != BackendEnum.VLLM:
        return
    try:
        validate_managed_lb_parameters(parameters)
        lb_mode = vllm_lb_mode(parameters)
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc
    if lb_mode != "multi_port_external" or mode_name == "vllm-nixl":
        return
    if mode_name == "vllm-mooncake":
        # Supervisor children share bootstrap configuration and register the
        # same local rank. Track the upstream contract before enabling it:
        # https://github.com/vllm-project/vllm/issues/51531
        # https://github.com/vllm-project/vllm/pull/51532
        raise BadRequestException(
            message="Multi-port External-LB with CUDA Mooncake PD is not supported: "
            "Supervisor children share bootstrap configuration and local ranks. "
            "See https://github.com/vllm-project/vllm/issues/51531."
        )
    detail = "Ascend PD" if mode_name == "vllm-ascend-mooncake" else mode_name
    raise BadRequestException(
        message=f"Multi-port External-LB with {detail} is not supported by GPUStack; "
        "only CUDA NIXL PD has a managed Multi-port integration."
    )


def validate_managed_pd_topology(model: Model, topology: ValidatedTopology) -> None:
    """Reject transport layouts that cannot launch on the selected Workers."""
    if (
        model.disaggregation is not None
        and model.disaggregation.mode == PDModeEnum.VLLM_MOONCAKE
        and vllm_lb_mode(model.backend_parameters) == "external"
        and topology.nnodes_within_dp > 1
    ):
        # Native bootstrap services are node-local to each complete DP rank.
        raise ValueError(
            "CUDA Mooncake External-LB requires each DP rank to fit on one Worker; "
            "cross-Worker TP/PP needs a separately managed bootstrap service."
        )


def _submitted_igw_stage_policies(model) -> dict:
    from gpustack.utils.pd_router_launch import resolve_router_launch

    router = find_role(model, "router")
    if router is None or model.disaggregation is None:
        return {}
    mode_name = model.disaggregation.mode.value
    if mode_name not in IGW_POLICY_MODES:
        return {}
    requested = model.disaggregation
    if requested.topology == "epd":
        mode = next(
            (
                recipe.mode_spec
                for recipe in load_pd_mode_catalog().recipes.get(mode_name, ())
                if recipe.topology == "epd"
                and recipe.router == "vLLM Router"
                and recipe.status == "active"
            ),
            None,
        )
    else:
        mode = get_pd_mode(mode_name)
    if mode is None or mode.router is None:
        return {}
    command = resolve_router_launch(model).command
    authored = safe_split(command) if command else []
    parameters = flatten_to_argv(router.backend_parameters)
    from gpustack.validation.pd.effective import argument_groups, overridden_parameters

    overridden = overridden_parameters(router)
    base = [
        token
        for name, tokens in argument_groups(
            authored if command else mode.router.command, tokenized=True
        )
        if name not in overridden
        for token in tokens
    ]
    if not uses_vllm_igw_policy(mode_name, base + parameters):
        return {}
    return igw_stage_policy_values(authored + parameters)


def _reject_igw_stage_policy_overrides(model, stored) -> None:
    policies = _submitted_igw_stage_policies(model)
    if not policies:
        return
    old_policies = (
        _submitted_igw_stage_policies(stored)
        if stored
        and stored.disaggregation
        and stored.disaggregation.mode == model.disaggregation.mode
        else {}
    )
    changed = [
        flag
        for flag, value in policies.items()
        if flag not in old_policies or old_policies[flag] != value
    ]
    if changed:
        raise BadRequestException(
            message=(
                "vLLM Router with --enable-igw uses a global routing policy. "
                f"Replace {', '.join(changed)} with --policy."
            )
        )


def _mode_renders_connector_key(mode, key: str) -> bool:
    """Whether any of the mode's roles renders `key` into its connector
    descriptor.

    Reads the descriptors rather than searching the serialized mode for
    `{{key}}`: a full-text search over `model_dump_json()` also matches the
    word appearing in a description, and misses a recipe that supplies a
    literal value instead of a placeholder. Both are the wrong answer for the
    question being asked, which is whether the user's value reaches the engine.
    """
    for role in (mode.roles or {}).values():
        if key in (role.connector or {}):
            return True
    return False


def _reject_a_policy_the_mode_cannot_apply(disaggregation) -> None:
    """`kv_load_failure_policy` is a vLLM/NIXL setting, not a platform one.

    Only `vllm-nixl` renders it. The SGLang modes have no equivalent concept
    at all -- their KV lifecycle is a bootstrap timeout that aborts the
    request, not a load that can fail and be retried -- and Mooncake's
    connector does not read the key. So there is nothing to implement on the
    other three; what there is, is a value the user weighed and set that then
    quietly does nothing.

    Which is why this rejects rather than warns, and only for a non-default
    value. `fail` is what an engine that never sees the setting does anyway,
    so refusing it would break every group on those modes to no purpose;
    `recompute` is the deliberate choice -- trade a 500 for a silent
    recomputation -- and a user who made it and got neither is worse off than
    one who was told the mode cannot honour it.

    Derived from the recipe rather than a list of mode names: a mode that
    starts rendering the key is accepted the moment it does, with nothing here
    to remember to update.
    """
    policy = disaggregation.kv_load_failure_policy
    default = DisaggregationSpec.model_fields["kv_load_failure_policy"].default
    if policy == default:
        return

    mode_name = disaggregation.mode.value
    mode = get_pd_mode(mode_name)
    if mode is None or _mode_renders_connector_key(mode, "kv_load_failure_policy"):
        return

    if disaggregation.mode == PDModeEnum.CUSTOM:
        # The one mode where the setting may well be reachable, just not from
        # here: `custom` injects nothing, so every connector key is the user's
        # to write. Pointing them at another mode would be the wrong advice.
        raise BadRequestException(
            message=(
                f"pd mode 'custom' injects no connector configuration, so "
                f"kv_load_failure_policy='{policy}' would be stored and never "
                f"reach the engine. Set it inside your own "
                f"--kv-transfer-config instead."
            )
        )

    raise BadRequestException(
        message=(
            f"pd mode '{mode_name}' cannot apply kv_load_failure_policy="
            f"'{policy}': its KV connector has no such setting, so the value "
            f"would be stored and never reach the engine. Leave it at "
            f"'{default}', or use a mode whose connector reads it."
        )
    )


def _reject_lora_under_disaggregation(field) -> None:
    """LoRA adapters and disaggregation cannot be asked for together yet.

    **The combination deploys and then refuses every request**, which is why
    it is refused here instead of documented. The group reaches `running` with
    all three members, the adapter's route `<base>:<adapter>` is created and
    reports a ready target, a chat against the base name answers 200 — and a
    chat against the adapter name answers 503 `No available workers`. The
    engines are innocent: prefill and decode each list the adapter in their own
    `GET /v1/models` and each answer a direct chat on it.

    The wall is the router in front of the group. Its worker registry is indexed
    by served-model name, and a member registers itself under `model_id:
    "{{model_name}}"` — the base name, once. So the registry has no entry under
    the adapter's name to hand the request to, and the honest reading of that is
    that adapter names are not part of a group's addressing scheme at all.
    Making them so is a change to the router's membership protocol, not a field
    on this model.

    Judged against the merged state, so neither direction of an update slips
    past: adding adapters to a group that already disaggregates, and adding
    disaggregation to a model that already carries adapters, are the same
    combination arriving from opposite sides.

    Admission-time only. A row that already holds both keeps reconciling — this
    is never consulted outside create and update — because refusing to converge
    a deployment that exists would take away the running base model too, and
    the base model is the part that works.
    """
    if not field("lora_list"):
        return

    raise BadRequestException(
        message=(
            "A disaggregated deployment cannot serve LoRA adapters. A group is "
            "addressed through its router, whose member table is indexed by "
            "served-model name, and its members register under the base model's "
            "name only — so a request naming an adapter reaches no member and "
            "fails with 'No available workers', even though both engines have "
            "the adapter loaded. Either remove the adapters from this "
            "deployment and serve them from a non-disaggregated one, which is "
            "unaffected, or remove the disaggregation."
        )
    )


def _reject_an_engine_that_cannot_be_disaggregated(
    model, roles, *, backend_families: Optional[Mapping[str, str]] = None
) -> None:
    """An engine PD does not apply to, whatever the mode.

    Distinct from the per-mode engine check further up, which asks whether a
    *recipe* can be injected into a role and lets `custom` through because it
    injects nothing. This one asks whether the engine can be disaggregated at
    all, and `custom` is not an exemption from it: supplying the connection
    parameters yourself does not give an engine a prompt KV cache to hand
    across. Without this, `custom` mode is a way around the check entirely --
    the `custom` recipe declares no `backends`, so the loop below does not run.

    Judged per role and against the model-level engine each role falls back to,
    because a group is only as disaggregable as the engine each member runs.
    """
    offenders = {
        get_backend(model, role)
        for role in roles
        if role.name not in (RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR)
        if get_backend_family(model, backend_families, role) not in PD_BACKENDS
    }
    if not offenders:
        return

    raise BadRequestException(
        message=(
            f"Backend {', '.join(sorted(offenders))} cannot be disaggregated. "
            f"Prefill/decode splits the prompt KV cache across two engines, "
            f"which only {', '.join(PD_BACKENDS)} do here. Deploy this model "
            f"without disaggregation, or switch it to one of those backends."
        )
    )


def _reject_cache_under_a_hand_written_mode(field, roles, disaggregation) -> None:
    """`custom` mode and an extended KV cache cannot be asked for together.

    Everywhere else the two compose: GPUStack folds the mode's connector and
    the cache's into one `MultiConnector`, which is what makes a disaggregated
    deployment with a shared cache a supported combination rather than a
    choice between them.

    `custom` is the one mode that injects no connection state at all — its
    whole contract is that the parameters are the user's. So there is nothing
    to compose the cache with, and quietly injecting a connector under a mode
    that promises not to would be the surprise this rejection exists to
    prevent. Written by hand, both still fit in one flag; the engine composes
    connectors and the user is the one holding the pen.
    """
    if disaggregation.mode != PDModeEnum.CUSTOM:
        return

    model_cache = field("extended_kv_cache")
    offenders = []
    for role in roles:
        cache = (
            role.extended_kv_cache
            if role.extended_kv_cache is not None
            else model_cache
        )
        if cache is None or not getattr(cache, "enabled", False):
            continue
        offenders.append(role.name)
    if offenders:
        names = ", ".join(repr(name) for name in offenders)
        subject = "Role" if len(offenders) == 1 else "Roles"
        verb = "enables" if len(offenders) == 1 else "enable"
        raise BadRequestException(
            message=(
                f"{subject} {names} {verb} the extended KV cache under pd "
                "mode 'custom', which injects no connector configuration at "
                "all — so there is nothing for GPUStack to compose the cache "
                "into. Either choose a pd mode that configures a connector, "
                "where the two are combined for you, or keep 'custom' and "
                "write the combined configuration into backend_parameters."
            )
        )


def validate_pd_cache_provider(
    disaggregation: Optional[DisaggregationSpec],
    provider_name: str,
    *,
    role: Optional[str] = None,
) -> None:
    """Validate the mode's support for a visible cache service and role.

    Args:
        disaggregation: The selected PD mode, or None for a standalone model.
        provider_name: The provider of a cache service already checked for access.
        role: The member using the service, or None for a model-level declaration.
    """
    if not disaggregation:
        return
    where = f" on role '{role}'" if role else ""
    mode = get_pd_mode(disaggregation.mode)
    if mode is None:
        raise BadRequestException(
            message=f"Unknown PD mode '{disaggregation.mode}'" + where
        )
    reason = mode.cache_service_reason(provider_name, role)
    if reason:
        raise BadRequestException(message=reason + where)
