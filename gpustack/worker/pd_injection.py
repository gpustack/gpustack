"""The PD-mode catalog turned into what one member's engine actually starts with.

`pd-modes.yaml` declares a recipe per mode and, inside it, per role: which
named port bands the role needs, which connector descriptor it runs, and which
env / args / files carry them. Nothing consumed that declaration until this
module: a group came up with the roles scheduled, the ports allocated and not
one `--kv-transfer-config` or `VLLM_NIXL_SIDE_CHANNEL_HOST` on any command
line, which is a deployment that looks healthy while serving aggregated.

The rendering itself is `gpustack.utils.template` — the same substitution the
shared-cache provider catalog uses, with the same three rules that make a
missing value diagnosable:

1. an unknown placeholder is left verbatim and logged, never blanked (a
   blank host is a plausible-looking wrong value; `{{worker_ip}}` reaching
   the engine is a `ZMQError: No such device` that names itself);
2. `{{ x }}` with inner spaces is not a placeholder;
3. env values do not see each other.

What this module adds is the *context*: the renderer takes a flat map keyed by
the whole dotted name, and assembling it — the instance's port bands, the
worker's NIC, the other roles' fields, the connector's lease window — is the
caller's job. That is what `_pd_variables` below does.
"""

import json
import logging
import re
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel

from gpustack.schemas.inference_backend import InferenceBackend, is_built_in_backend
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelSpecBase,
    BackendEnum,
    RoleEffectiveModel,
    find_role,
    frozen_backend_family,
    get_backend,
    get_backend_family,
    is_frozen_pd_role,
    role_effective_model,
    require_backend_family,
)
from gpustack.schemas.pd_modes import (
    PDKVLeaseTargetEnum,
    PDMode,
    PDModeRole,
    PDPortSpec,
)
from gpustack.server.pd.mode_catalog import get_pd_mode
from gpustack.validation.pd.roles import validate_managed_pd_topology
from gpustack.validation.pd.effective import (
    argument_groups,
    suppressed_environment,
    suppressed_parameters,
)
from gpustack.utils.command import (
    find_int_parameter,
    find_last_int_parameter,
    find_last_parameter,
    flatten_to_argv,
    safe_split,
)
from gpustack.utils.context_length import vllm_placement_arguments
from gpustack.utils.inference_backend import (
    backend_family_from_definition,
    vllm_launch_model,
)
from gpustack.utils.vllm_topology import (
    ValidatedTopology,
    managed_lb_parallelism,
    model_executor_backend,
    normalize_vllm_parameters,
    parse_user_parallelism,
    validate_multinode_topology,
    vllm_lb_mode,
)
from gpustack.utils.template import render, render_values
from gpustack.worker.kv_transfer import KV_TRANSFER_CONFIG_FLAG

logger = logging.getLogger(__name__)

RoleBackendResolver = Callable[[ModelSpecBase, str], Optional[InferenceBackend]]

_WHOLE_PLACEHOLDER = re.compile(r"^\{\{[A-Za-z_][A-Za-z0-9_.]*\}\}$")
"""A value that is nothing but one placeholder. Such a value renders to its
source's own type — a port band's base is a number in a connector descriptor,
not the string "5600" — while a value with text around it stays a string."""

# Parallelism is not a `RoleSpec` field: it is an engine parameter, and the
# Ascend recipe needs each side's connector config to carry the other side's.
# Read from the engine's effective arguments. If a role spans workers, its
# topology determines undeclared dimensions. An unresolved dimension stops a
# launch that depends on it, before the peers can disagree at handshake.
_PARALLELISM_ALIASES: Dict[str, List[str]] = {
    "tensor_parallel_size": ["tensor-parallel-size", "tp", "tp-size"],
    "data_parallel_size": ["data-parallel-size", "dp", "dp-size"],
    "pipeline_parallel_size": ["pipeline-parallel-size", "pp", "pp-size"],
}

ACCELERATOR_COUNT_KEY = "accelerator_count"
"""Deliberately not in `_PARALLELISM_ALIASES`: it is read off the schedule --
the cards the member actually received -- rather than parsed out of the
parameters, so it needs no aliases and cannot disagree with what was placed."""


def band_specs_for(model, role: Optional[str], *, context: str = "") -> List:
    """The port bands this role's connector declares, or none.

    Empty for a plain deployment, for a role with no declaration, and for a
    catalog that cannot answer -- the last one logged, because a band that
    should exist and does not is a launch that will fail further down naming
    the placeholder.

    One reader for the scheduler and the worker both. They ask the same
    question at two moments (budgeting room, then allocating it), and an answer
    that differed between them would be a scheduler promising a worker space
    the worker then cannot find.
    """
    from gpustack.schemas.models import RoleNameEnum

    disaggregation = getattr(model, "disaggregation", None)
    mode_name = getattr(disaggregation, "mode", None)
    if not mode_name or not role:
        return []

    try:
        mode = getattr(model, "_frozen_pd_mode", None) or get_pd_mode(str(mode_name))
    except Exception as e:
        # A broken catalog fails the server at start-up. Here it must not take
        # down an otherwise startable instance, nor scheduling on its way past.
        logger.warning(
            "Failed to load the PD mode catalog while resolving port bands "
            "for %s: %s",
            context or f"role {role!r}",
            e,
        )
        return []
    if mode is None:
        logger.warning(
            "%s declares PD mode '%s', which is not in the catalog. No named "
            "ports assigned.",
            context or f"Role {role!r}",
            mode_name,
        )
        return []

    # A router's declaration lives on `mode.router`, not in `mode.roles` -- it
    # is a command line, not an engine.
    holder = mode.router if role == RoleNameEnum.ROUTER.value else mode.role(role)
    specs = list(getattr(holder, "ports", None) or [])
    if getattr(disaggregation, "topology", None) == "epd" and mode.name != "custom":
        # NIXL offsets by DP rank. ECMooncake also binds one listener per TP
        # rank, so the accelerator count covers cases with more than one
        # pipeline stage too.
        counts = {
            "kv_side_channel": "{{data_parallel_size}}",
            "ec_control": "{{accelerator_count}}",
        }
        specs = [
            (
                spec.model_copy(update={"count": counts[spec.name]})
                if spec.count == 1 and spec.name in counts
                else spec
            )
            for spec in specs
        ]
    if (
        mode.name == "vllm-mooncake"
        and role == "prefill"
        and _external_mooncake_prefill(model, role)
    ):
        # Each separately launched Prefill rank owns a bootstrap listener.
        specs = [
            (
                spec.model_copy(update={"count": "{{data_parallel_size}}"})
                if spec.name == "bootstrap"
                else spec
            )
            for spec in specs
        ]
    return specs


def _external_mooncake_prefill(model: Model, role: str) -> bool:
    effective = (
        model
        if isinstance(model, RoleEffectiveModel)
        else role_effective_model(model, role)
    )
    return (
        vllm_lb_mode(vllm_placement_arguments(effective, role=role), tokenized=True)
        == "external"
    )


def band_count_key(spec) -> Optional[str]:
    """The placeholder a templated `count` names, or None for a literal width.

    Exposed so a caller can say *why* a band did not resolve without reparsing
    the template itself -- "no accelerators assigned" and "no such parallelism
    parameter" send an operator to two different places.
    """
    count = spec.count
    if isinstance(count, int):
        return None
    return count[2:-2] if count.startswith("{{") and count.endswith("}}") else count


def band_width(
    spec,
    *,
    cards: int,
    backend_parameters,
    last_wins: bool = False,
    tokenized: bool = False,
) -> Optional[int]:
    """How wide one declared band is, or None when nothing can say.

    A templated `count` is the connector's own rule about its base. Two
    spellings resolve here:

    `{{accelerator_count}}` -- the accelerators this member was scheduled onto.
    Mooncake's `kv_port` is a base and the connector binds one port per *worker
    rank*, not per tensor-parallel rank:

        handshake_port = kv_port
                       + data_parallel_rank * tp_size * pp_size * pcp_size
                       + (pp_rank * pcp_size + pcp_rank) * tp_size + tp_rank

    so the band a member holds is `dp x tp x pp x pcp` wide -- its card count. A
    `{{tensor_parallel_size}}` reading of the same rule is indistinguishable at
    TP8/DP1 and wrong at DP4xTP4, where it reserves 4 ports for a member that
    binds 16.

    `{{tensor_parallel_size}}` and friends -- the parallelism *this role* starts
    with, read off the same parameter spellings `render_pd_injection` reads for
    the `tp_size` it renders into the connector descriptor. The two have to
    agree, which is why they share one alias table.

    An absent DP size defaults to 1 for a single-node engine. Other absent
    parallelism remains unresolved: GPUStack injects tensor parallelism further
    down the vLLM path, so "the user did not write -tp" does not mean "one rank". The two
    failure modes are not comparable either: a band one port wide where the
    connector binds eight is exactly the collision this mechanism exists to
    prevent, and it surfaces as an instance wedged in `starting`, while an
    unallocated band leaves `{{ports.<name>}}` in the launch for the engine to
    reject by name.

    The caller decides what None costs -- the budget counts it as zero, the
    allocator skips it and says so -- which is the one place the two sides
    legitimately differ.
    """
    if isinstance(spec.count, int):
        return max(spec.count, 1)

    key = band_count_key(spec)

    if key == ACCELERATOR_COUNT_KEY:
        # No accelerators means either a role that claims none (a router, which
        # declares no KV band) or a member not yet scheduled. Neither is a width.
        return cards if cards >= 1 else None

    aliases = _PARALLELISM_ALIASES.get(key)
    if not aliases:
        return None
    if last_wins:
        resolved = find_last_int_parameter(
            normalize_vllm_parameters(backend_parameters, tokenized=tokenized),
            aliases,
            tokenized=True,
        )
    else:
        resolved = find_int_parameter(backend_parameters or [], aliases)
    if resolved is not None and resolved >= 1:
        return resolved
    if key == "data_parallel_size" and resolved is None:
        return 1
    return None


def member_band_width(
    spec: PDPortSpec,
    model: Model,
    gpu_per_node: List[int],
    *,
    backend_family: Optional[str] = None,
    role: Optional[str] = None,
) -> Optional[int]:
    """Resolve a shared port band covering every rank of one member.

    Args:
        spec: The connector's port declaration.
        model: The role-effective model used to launch the engine.
        gpu_per_node: Scheduled accelerator counts, primary first.

    Returns:
        Band width, or None when the declaration cannot be resolved.

    A spanning member carries one base and width to all its hosts. Reserving
    the global range on each host covers global DP offsets even when a host
    runs only the last ranks. MP defaults use the same topology resolver as
    the vLLM command builder; the Ray path defaults to DP1.
    """
    key = band_count_key(spec)
    is_vllm = (
        require_backend_family(get_backend(model), backend_family)
    ) == BackendEnum.VLLM
    parameters = (
        vllm_placement_arguments(model, role=role)
        if is_vllm
        else model.backend_parameters
    )
    if is_vllm and key == "data_parallel_size":
        if vllm_lb_mode(parameters, tokenized=True) != "internal":
            return managed_lb_parallelism(parameters, gpu_per_node, tokenized=True).dp
        if len(gpu_per_node) > 1 and model_executor_backend(model, role=role) == "mp":
            try:
                return validate_multinode_topology(
                    gpu_per_node,
                    parse_user_parallelism(parameters, last_wins=True, tokenized=True),
                ).dp
            except ValueError as e:
                logger.warning(
                    "Cannot resolve port band %r for model %r: %s",
                    spec.name,
                    getattr(model, "name", None),
                    e,
                )
                return None
    if (
        key == "data_parallel_size"
        and getattr(getattr(model, "disaggregation", None), "topology", None) == "epd"
    ):
        dp = parse_user_parallelism(parameters, last_wins=True, tokenized=is_vllm).dp
        return max(dp or 1, 1)
    return band_width(
        spec,
        cards=sum(gpu_per_node),
        backend_parameters=parameters,
        last_wins=is_vllm,
        tokenized=is_vllm,
    )


# The RoleSpec fields worth exposing as {{roles.<role>.<field>}}. The
# deployment-shaped overrides (env, backend_parameters, selectors) are
# deliberately not among them: they are lists and mappings, and a template can
# only ever want a scalar.
_ROLE_SCALAR_FIELDS = (
    "name",
    "replicas",
    "backend",
    "backend_version",
    "image_name",
)


class PDInjectionError(Exception):
    """A PD injection that cannot be rendered into a correct launch.

    Raised, not degraded. A shared cache that fails to attach leaves a
    servable instance; a PD member that starts without its connector state
    joins a group it cannot hand KV to, returns 200s, and reports every NIXL
    metric as zero. The two failure postures have to differ.
    """


class PDInjection(BaseModel):
    """What one member's engine launch gains from its PD role."""

    env: Dict[str, str] = {}
    args: List[str] = []
    files: Dict[str, str] = {}
    """Container path -> contents; written by the serving script before the
    engine starts (Mooncake's transfer-engine config is read only from a file
    the engine is pointed at, so nothing else can carry it)."""
    host_mounts: List[str] = []
    """Host directories to bind read-only at the same path inside the container."""
    host_files: List[str] = []
    """Host files to bind read-only without copying or generating their contents."""
    kv_transfer_override: Optional[str] = None
    """Rendered explicit descriptor that replaces the draft argv value at launch."""
    variables: Dict[str, object] = {}
    """Placement variables shared by injected defaults and editable overrides."""

    def apply_kv_transfer_override(self, argv: List[str]) -> List[str]:
        if self.kv_transfer_override is None:
            return argv
        for index in range(len(argv) - 1, -1, -1):
            flag, equals, _ = argv[index].partition("=")
            if flag.replace("_", "-") != KV_TRANSFER_CONFIG_FLAG:
                continue
            if equals:
                return (
                    argv[:index]
                    + [flag + "=" + self.kv_transfer_override]
                    + argv[index + 1 :]
                )
            return argv[: index + 1] + [self.kv_transfer_override] + argv[index + 2 :]
        return argv


def _injection_role(model, instance):
    disaggregation = getattr(model, "disaggregation", None)
    role_name = getattr(instance, "role", None)
    if disaggregation is None or not role_name:
        return None, None

    mode_name = _enum_value(getattr(disaggregation, "mode", None))
    mode = getattr(model, "_frozen_pd_mode", None)
    if mode is None and mode_name:
        mode = get_pd_mode(mode_name)
    if mode is None:
        # The loader asserts the catalog and PDModeEnum agree at start-up, so
        # this is only reachable from a caller holding a mode this process
        # never loaded. Loud, because the symptom is silent aggregation.
        logger.warning(
            "PD mode '%s' is not in the catalog; instance %s (role '%s') starts "
            "with no connector configuration at all.",
            mode_name,
            getattr(instance, "name", None),
            role_name,
        )
        return None, None

    if mode.name == "custom" and getattr(model, "_frozen_pd_mode", None) is not None:
        # A Custom recipe can reserve backend version ports. Its connection
        # arguments and environment come from the frozen backend and role.
        return None, None
    is_epd = getattr(disaggregation, "topology", None) == "epd"
    if is_epd and mode.role("encoder") is None:
        raise PDInjectionError(
            "E/P/D recipe must be bound before rendering engine arguments."
        )

    role = mode.role(role_name)
    if role is None:
        if is_epd and role_name in ("encoder", "prefill", "decode"):
            raise PDInjectionError(f"E/P/D recipe lacks engine role '{role_name}'.")
        return None, None
    return mode, role


def _render_bound_kv_override(effective, context, where, *, template_only=False):
    raw = find_last_parameter(
        effective.backend_parameters or [],
        ("kv-transfer-config", "kv_transfer_config"),
    )
    if template_only and not _ANY_PLACEHOLDER.search(raw or ""):
        return None
    try:
        override = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise PDInjectionError(
            f"{where}: invalid explicit KV transfer config"
        ) from error
    return json.dumps(
        _render_tree(override, context, f"{where} connector"),
        separators=(",", ":"),
    )


def _role_launch_model(
    effective: ModelSpecBase,
    role_name: str,
    resolve_role_backend: Optional[RoleBackendResolver],
    *,
    backend_family: Optional[str] = None,
) -> Tuple[ModelSpecBase, str]:
    """Resolve the role's engine family and attach its vLLM launch inputs."""
    if is_frozen_pd_role(effective, role_name):
        role = find_role(effective, role_name)
        return effective, (
            frozen_backend_family(effective, role)
            or backend_family
            or get_backend_family(effective, {}, role)
        )

    backend = get_backend(effective)
    definition = None
    if resolve_role_backend is not None and (
        (backend_family or backend) == BackendEnum.VLLM
        or (backend_family is None and not is_built_in_backend(backend))
    ):
        definition = resolve_role_backend(effective, role_name)
    family = backend_family or backend_family_from_definition(
        backend, definition, role=role_name
    )
    if family == BackendEnum.VLLM and definition is not None:
        effective = vllm_launch_model(effective, role_name, definition)
    return effective, family


def _injection_model(model, mode, role_name, backend_family, resolve_role_backend):
    effective = role_effective_model(model, role_name)
    effective, family = _role_launch_model(
        effective, role_name, resolve_role_backend, backend_family=backend_family
    )
    if (
        effective.backend
        and not is_built_in_backend(effective.backend)
        and mode.backends
        and family not in mode.backends
    ):
        raise PDInjectionError(
            f"PD mode '{mode.name}' cannot configure backend '{effective.backend}' "
            f"on role '{role_name}'."
        )
    return effective, family


def render_pd_injection(
    model,
    instance,
    variables: Dict[str, object],
    peers: Optional[Dict[str, List[Tuple[str, int]]]] = None,
    *,
    backend_family: Optional[str] = None,
    dp_rank: Optional[int] = None,
    resolve_role_backend: Optional[RoleBackendResolver] = None,
) -> Optional[PDInjection]:
    """Render this instance's role of `pd-modes.yaml` into env / args / files.

    `model` is the **unprojected** Model: it has to answer for every role, not
    just this one. `{{roles.decode.tensor_parallel_size}}` read off a
    projection would resolve decode's inherited parameters against *prefill's*
    effective ones, because a projection has already pushed the running role's
    overrides up to the Model level — a wrong number rather than a failure.
    The current role's own effective values are re-derived here, so nothing is
    lost by taking the unprojected spec.

    `variables` is the deployment-level context (`_template_variables()`),
    already carrying `{{worker_ip}}` / `{{port}}` / `{{role}}` / `{{group_id}}`
    and the two values only the worker can resolve, `{{net_device}}` and
    `{{runner_image}}`. Everything else is assembled here.

    Returns None when this is not a PD instance — no `disaggregation`, no
    role, an unknown mode, or a role the recipe injects nothing into
    (`custom`, and the router, whose command is assembled by the router path
    rather than merged into an engine's). The caller then takes today's path
    byte for byte.

    `dp_rank` identifies one managed vLLM logical engine. Its physical node
    fragments share the same connector identity; omitting it preserves legacy
    and SGLang injection behavior.

    `resolve_role_backend` supplies the backend definition selected by each role
    with live launch settings. Frozen projections carry their own family and argv.

    `peers` is only meaningful for a router. It is accepted so the signature
    is the one the router path will call, and ignored here: a router's role is
    not in `mode.roles`, so this returns None before reaching it. P and D
    never read across roles for an address (they rendezvous through the
    connector), which is why nothing else needs it.
    """
    mode, role = _injection_role(model, instance)
    if role is None:
        return None
    role_name = instance.role
    spec = find_role(model, role_name)

    if peers:
        logger.debug(
            "Ignoring peer addresses for role '%s': peers are the router's, and "
            "the router's command is not assembled here.",
            role_name,
        )

    effective, family = _injection_model(
        model, mode, role_name, backend_family, resolve_role_backend
    )
    user_owns_kv_config = _user_owns_kv_transfer_config(role, effective)
    topology = _managed_parallelism(
        effective, instance, dp_rank=dp_rank, backend_family=family
    )

    rank_variables = dict(variables)
    if dp_rank is not None:
        rank_variables["dp_rank"] = dp_rank
    context = _pd_variables(
        model,
        mode,
        instance,
        effective,
        rank_variables,
        topology=topology,
        backend_family=family,
        resolve_role_backend=resolve_role_backend,
    )
    if mode.name == "vllm-mooncake" and role_name == "prefill" and dp_rank is not None:
        band = (instance.named_ports or {}).get("bootstrap")
        if band is None or band.count != topology.dp:
            raise PDInjectionError(
                "External-LB Mooncake requires a bootstrap port for every DP rank; "
                "recreate the instance to reserve the complete band."
            )
        context["ports.bootstrap"] = band.base + dp_rank
    where = f"PD mode '{mode.name}' role '{role_name}'"

    suppressed_env = suppressed_environment(spec)
    env = dict(
        render_values(
            {
                key: value
                for key, value in role.env.items()
                if key not in suppressed_env
            },
            context,
        )
        or {}
    )
    _apply_kv_lease_env(mode, env, where)
    kv_transfer_override = None
    if (
        getattr(model, "_frozen_pd_mode", None) is not None
        and mode.name in ("vllm-nixl", "vllm-ascend-mooncake")
        and role_name in ("prefill", "decode")
        and family == BackendEnum.VLLM
        and user_owns_kv_config
    ):
        kv_transfer_override = _render_bound_kv_override(
            effective, context, where, template_only=mode.name == "vllm-ascend-mooncake"
        )

    excluded = suppressed_parameters(spec) | {
        flag for flag, _ in argument_groups(effective.backend_parameters or []) if flag
    }
    if effective.run_command:
        excluded.update(
            flag
            for flag, _ in argument_groups(
                safe_split(effective.run_command), tokenized=True
            )
            if flag
        )
    args = [
        render(token, context, context=f"{where} args")
        for flag, tokens in argument_groups(role.args, tokenized=True)
        if flag not in excluded
        for token in tokens
    ]
    descriptor = (
        None
        if user_owns_kv_config or KV_TRANSFER_CONFIG_FLAG in excluded
        else _render_tree(role.connector, context, f"{where} connector")
    )
    if user_owns_kv_config:
        # Warning rather than info, and level with the env override beside it:
        # the recipe's connector is the whole of what makes the role talk to
        # its peer, so withholding it can leave a group that starts, serves and
        # transfers nothing. A deliberate override is worth one line of log; an
        # accidental one is worth finding.
        logger.warning(
            "Role '%s' sets %s itself; PD mode '%s' is not adding its own "
            "connector descriptor. The role's own value is what the engine "
            "gets.",
            role_name,
            KV_TRANSFER_CONFIG_FLAG,
            mode.name,
        )
    if dp_rank is not None:
        if (
            mode.name == "vllm-ascend-mooncake"
            and role_name == "decode"
            and topology.pp > 1
        ):
            logger.warning(
                "Ascend decode pipeline parallelism requires target-runtime "
                "validation of non-layerwise KV transfer."
            )
        if descriptor:
            descriptor["engine_id"] = managed_pd_engine_id(instance, dp_rank)
    if descriptor:
        # Rendered whole, as this role's own connector. If an extended KV cache
        # also contributes one, `kv_transfer.compose_kv_transfer_config` folds
        # the two into a MultiConnector once the whole argv exists — the two
        # are complementary, and which of them a role should ask first is a
        # property of the role, not of this render.
        args += [
            KV_TRANSFER_CONFIG_FLAG,
            json.dumps(descriptor, separators=(",", ":")),
        ]

    files = {
        render(path, context, context=f"{where} file path"): render(
            content, context, context=f"{where} file {path}"
        )
        for path, content in (role.files or {}).items()
    }

    # Deduplicated in declaration order: two roles of one recipe naming the
    # same path is normal, and a repeated bind is an error in some runtimes.
    host_mounts = list(
        dict.fromkeys(
            render(path, context, context=f"{where} host mount")
            for path in (role.host_mounts or [])
        )
    )

    host_files = list(
        dict.fromkeys(
            render(path, context, context=f"{where} host file")
            for path in (role.host_files or [])
        )
    )

    injection = PDInjection(
        env=env,
        args=args,
        files=files,
        host_mounts=host_mounts,
        host_files=host_files,
        kv_transfer_override=kv_transfer_override,
        variables=context,
    )
    _refuse_unrendered(injection, where)
    if getattr(
        model.disaggregation, "topology", None
    ) == "epd" and mode.name.startswith("vllm-"):
        _validate_epd_args(role_name, injection.args, context, excluded)
    logger.info(
        "PD injection for role '%s' of mode '%s': %d env, %d args, %d files.",
        role_name,
        mode.name,
        len(injection.env),
        len(injection.args),
        len(injection.files),
    )
    return injection


_ANY_PLACEHOLDER = re.compile(r"\{\{[A-Za-z_][A-Za-z0-9_.]*\}\}")


def _validate_epd_args(
    role: str, args: List[str], context: Dict[str, object], excluded: set
) -> None:
    ec_flag = "--ec-transfer-config"
    if ec_flag in excluded:
        pass  # The deployment has replaced or suppressed this default.
    elif role == "decode":
        if ec_flag in args:
            raise PDInjectionError(
                "Decode receives KV from Prefill and has no EC control address."
            )
    elif args.count(ec_flag) != 1:
        raise PDInjectionError(
            f"E/P/D recipe must provide exactly one {ec_flag} for {role}."
        )
    else:
        try:
            descriptor = json.loads(args[args.index(ec_flag) + 1])
        except (IndexError, ValueError) as error:
            raise PDInjectionError(
                f"Invalid E/P/D EC configuration for {role}."
            ) from error
        expected_role = "ec_producer" if role == "encoder" else "ec_consumer"
        if (
            not isinstance(descriptor, dict)
            or descriptor.get("ec_connector") != "ECMooncakeConnector"
            or descriptor.get("ec_role") != expected_role
        ):
            raise PDInjectionError(
                f"E/P/D recipe needs ECMooncakeConnector with {expected_role} for {role}."
            )
        if role == "prefill" and (
            not context.get("worker_ip")
            or not context.get("ports.ec_control")
            or descriptor.get("ec_ip") != context.get("worker_ip")
            or descriptor.get("ec_port") != context.get("ports.ec_control")
        ):
            raise PDInjectionError(
                "Prefill EC address must match the Worker IP and ec_control port."
            )

    embeds = "--enable-mm-embeds"
    if role in ("prefill", "decode") and embeds not in args and embeds not in excluded:
        raise PDInjectionError(f"E/P/D recipe must enable media embeds for {role}.")


def managed_pd_engine_id(instance: ModelInstance, dp_rank: int) -> str:
    """Identify a logical PD engine independently of its physical node fragment."""
    return f"gpustack-{instance.id}-r{instance.restart_count or 0}-dp{dp_rank}"


def _managed_parallelism(
    effective,
    instance,
    *,
    backend_family: Optional[str] = None,
    dp_rank: Optional[int] = None,
) -> Optional[ValidatedTopology]:
    """Resolve the same complete allocation that managed vLLM commands consume."""
    family = require_backend_family(get_backend(effective), backend_family)
    servers = getattr(instance, "distributed_servers", None)
    if (
        servers is None
        or getattr(servers, "workloads", None) is None
        or family != BackendEnum.VLLM
    ):
        if dp_rank is not None:
            raise PDInjectionError('dp_rank requires a managed vLLM PD instance')
        return None
    counts = [len(getattr(instance, "gpu_indexes", None) or [])] + [
        len(worker.gpu_indexes or [])
        for worker in getattr(servers, "subordinate_workers", None) or []
    ]
    try:
        topology = managed_lb_parallelism(
            vllm_placement_arguments(effective, role=instance.role),
            counts,
            tokenized=True,
        )
        validate_managed_pd_topology(effective, topology)
    except ValueError as exc:
        raise PDInjectionError(
            f"Cannot resolve managed PD rank topology: {exc}"
        ) from exc
    if dp_rank is not None and not 0 <= dp_rank < topology.dp:
        raise PDInjectionError(
            f'Managed PD rank {dp_rank} is outside the allocated DP world '
            f'of size {topology.dp}'
        )
    return topology


def _refuse_unrendered(injection: "PDInjection", where: str) -> None:
    """Stop a launch carrying a placeholder that never got a value.

    The renderer deliberately leaves an unknown name in place rather than
    blanking it, because a blank is a plausible-looking wrong value. That is
    right for the render and wrong for the launch: the string then travels all
    the way into the engine.

    An *argument* survives that trip visibly — vLLM echoes its argv into the
    log, and the log scanner recognises the shape. An *environment variable*
    does not. `HCCL_SOCKET_IFNAME={{net_device}}` reaches HCCL as the literal
    name of an interface that does not exist, and what comes back is a
    transport that quietly never connects. A placeholder gets this far whenever
    a host has several candidate NICs and `derive_net_device` refuses to guess
    between them — a defensible refusal with an invisible consequence. (A
    recipe whose `{{net_device}}` is a control-plane socket is derived from
    `Worker.ifname` and never arrives here that way; every other route to an
    underivable NIC does.)

    So the check moves to where both halves are already in hand and neither
    has left the process yet. Raising rather than warning, for the reason
    `PDInjectionError` exists: a PD member that starts without its connection
    state joins a group it cannot hand KV to and answers 200 to everything.
    """
    unrendered = []
    for name, value in sorted(injection.env.items()):
        for match in _ANY_PLACEHOLDER.finditer(str(value)):
            unrendered.append(f"{name}={match.group(0)}")
    for token in injection.args:
        for match in _ANY_PLACEHOLDER.finditer(str(token)):
            unrendered.append(match.group(0))
    for path in [*injection.host_mounts, *injection.host_files]:
        # An unrendered mount path is the same class of failure as an
        # unrendered env: the bind either fails or creates an empty directory
        # where the transport expects a file, and neither says why.
        for match in _ANY_PLACEHOLDER.finditer(str(path)):
            unrendered.append(match.group(0))
    for match in _ANY_PLACEHOLDER.finditer(injection.kv_transfer_override or ""):
        unrendered.append(match.group(0))
    for path, content in sorted(injection.files.items()):
        # The most invisible of the four. A placeholder here is in no argv echo
        # and no environment -- it is written into a config file the engine
        # reads, and the interface name or port band it was meant to carry is
        # exactly what a transfer engine fails on, far from anything that names
        # the cause.
        for match in _ANY_PLACEHOLDER.finditer(str(path)):
            unrendered.append(match.group(0))
        for match in _ANY_PLACEHOLDER.finditer(str(content)):
            unrendered.append(f"{path}: {match.group(0)}")

    if not unrendered:
        return

    # Named individually rather than counted: the operator has to know which
    # one to go and set, and `{{net_device}}` and `{{ports.kv_port}}` are
    # fixed in entirely different places.
    raise PDInjectionError(
        f"{where}: {len(unrendered)} configuration value(s) would reach the "
        f"engine unrendered — {', '.join(unrendered)}. A placeholder with no "
        "value is a port band that was not allocated, a network interface "
        "that could not be derived (set `kv_transfer_ifname` on the worker when the "
        "host has several), or a parallelism the role never declared."
    )


def _pd_variables(
    model,
    mode: PDMode,
    instance,
    effective,
    variables: Dict[str, object],
    *,
    topology: Optional[ValidatedTopology],
    backend_family: str,
    resolve_role_backend: Optional[RoleBackendResolver],
) -> Dict[str, object]:
    """The deployment context plus everything only the catalog's consumer can
    resolve. Flat and dotted, because that is the renderer's contract."""
    context: Dict[str, object] = dict(variables or {})
    context.update(_port_variables(instance))
    if "ports.kv_events_replay" in context:
        context["kv_event_topic"] = managed_pd_engine_id(
            instance, context.get("dp_rank", 0)
        )
    context.update(_disaggregation_variables(getattr(model, "disaggregation", None)))
    context.update(_kv_lease_variables(mode))
    own_fields = _role_fields(
        effective,
        instance.role,
        instance,
        topology=topology,
        is_vllm=backend_family == BackendEnum.VLLM,
    )
    context.update(
        _cross_role_variables(
            model,
            instance,
            own_fields,
            running_backend=get_backend(effective),
            running_family=backend_family,
            resolve_role_backend=resolve_role_backend,
        )
    )
    if mode.connector_variants:
        context["pd_connector"] = _pd_connector(model, mode)
    # The running role's own fields, unprefixed: a declaration referring to
    # its own parallelism writes {{tensor_parallel_size}}, and only the
    # cross-role case needs the prefix.
    context.update(own_fields)
    return context


def _pd_connector(model, mode: PDMode) -> str:
    if getattr(model, "_frozen_pd_mode", None) is not None:
        prefill = mode.role("prefill")
        connector = prefill.connector.get("kv_connector") if prefill else None
        # A saved connector also supplies the variable in user-edited recipe JSON.
        if isinstance(connector, str) and connector in mode.connector_variants.values():
            return connector
    variant = (getattr(model, "meta", None) or {}).get(
        "pd_connector_variant"
    ) or mode.default_connector_variant
    if not isinstance(variant, str) or variant not in mode.connector_variants:
        if (
            not isinstance(mode.default_connector_variant, str)
            or mode.default_connector_variant not in mode.connector_variants
        ):
            raise PDInjectionError(
                f"PD mode '{mode.name}' declares connector variants but no "
                "usable default_connector_variant"
            )
        logger.warning(
            "Unsupported PD connector variant metadata for model %s; using %s",
            getattr(model, "id", None),
            mode.default_connector_variant,
        )
        variant = mode.default_connector_variant
    return mode.connector_variants[variant]


def _port_variables(instance) -> Dict[str, object]:
    """`{{ports.<name>}}` is a band's base, `{{ports.<name>.count}}` its width.

    A band the allocator has not written yet is simply absent, so the
    placeholder survives into the launch with a warning beside it — which is
    what an unallocated connector port should look like, rather than a port 0
    the engine binds happily.
    """
    context: Dict[str, object] = {}
    for name, band in (getattr(instance, "named_ports", None) or {}).items():
        base = (
            band.get("base") if isinstance(band, dict) else getattr(band, "base", None)
        )
        count = (
            band.get("count", 1)
            if isinstance(band, dict)
            else getattr(band, "count", 1)
        )
        if base is None:
            continue
        context[f"ports.{name}"] = base
        context[f"ports.{name}.count"] = count
    return context


def _disaggregation_variables(disaggregation) -> Dict[str, object]:
    """`DisaggregationSpec`'s own fields, e.g. `{{kv_load_failure_policy}}`."""
    if disaggregation is None:
        return {}
    try:
        dumped = disaggregation.model_dump(mode="json")
    except Exception:  # pragma: no cover - a caller passing a stand-in
        return {}
    return {key: value for key, value in dumped.items() if value is not None}


def _kv_lease_variables(mode: PDMode) -> Dict[str, object]:
    """The connector's KV lease window, keyed by the name it is configured
    under (`{{kv_lease_duration}}` for NIXL).

    GPUStack's own default wins over the engine's when the catalog declares
    one: the point of the registry is one window across connectors instead of
    inheriting a 30s-to-480s spread from whichever connector a mode happens
    to use.
    """
    lease = mode.kv_lease
    if lease is None or not lease.settable or not lease.param:
        return {}
    value = lease.gpustack_default
    if value is None:
        value = lease.engine_default
    if value is None:
        return {}
    return {lease.param: value}


def _apply_kv_lease_env(mode: PDMode, env: Dict[str, str], where: str) -> None:
    """Set the lease window when the connector takes it as an env var.

    `inject_to: env` is otherwise a declaration nothing acts on: unlike
    `connector_extra_config`, no role declaration mentions the variable — an
    env-configured window would silently keep the engine's default (8 minutes
    for Mooncake, 16x NIXL's, with no Prometheus counter to notice it). A
    declaration that does mention it, or a per-model env, still wins.
    """
    lease = mode.kv_lease
    if lease is None or not lease.settable or not lease.param:
        return
    if lease.inject_to != PDKVLeaseTargetEnum.ENV:
        return
    if lease.param in env:
        return
    value = lease.gpustack_default
    if value is None:
        return
    logger.debug("%s: setting KV lease window %s=%s", where, lease.param, value)
    env[lease.param] = str(value)


def _selector_spans_workers(role) -> bool:
    """Identify a peer selector that lists cards from multiple workers."""
    selector = getattr(role, "gpu_selector", None)
    gpu_ids = getattr(selector, "gpu_ids", None) if selector is not None else None
    if not gpu_ids:
        return False
    # "worker_name:device:index" -- more than one worker name and the member is
    # distributed, so the card count is not the world size.
    return len({str(gpu_id).rsplit(":", 2)[0] for gpu_id in gpu_ids}) > 1


def _selector_cards_per_replica(role) -> Optional[int]:
    """Read a peer's card count from its own single-worker selector.

    An explicit per-replica count takes precedence. The full selector count
    describes one replica when the role declares a single replica.
    """
    if _selector_spans_workers(role):
        return None

    selector = getattr(role, "gpu_selector", None)
    gpu_ids = getattr(selector, "gpu_ids", None) if selector is not None else None
    if not gpu_ids:
        return None

    per_replica = getattr(selector, "gpus_per_replica", None)
    if not per_replica:
        if (getattr(role, "replicas", None) or 1) != 1:
            return None
        per_replica = len(gpu_ids)
    return per_replica if per_replica >= 1 else None


def _cross_role_variables(
    model,
    instance,
    own_fields: Dict[str, object],
    *,
    running_backend: str,
    running_family: str,
    resolve_role_backend: Optional[RoleBackendResolver],
) -> Dict[str, object]:
    """`{{roles.<role>.<field>}}` — the coupling Mooncake needs and NIXL does
    not: prefill's connector config carries decode's parallelism and vice
    versa. Each role is resolved through its own projection, so a role that
    overrides nothing reads the Model-level value rather than the running
    role's.

    `instance` is the running member and belongs to exactly one of these
    roles. Handing it to all of them made the *other* side's implicit tensor
    parallelism the running member's card count: a four-card prefill rendering
    `{{roles.decode.tensor_parallel_size}}` as 4 while decode runs on one card
    writes a number into the Mooncake descriptor that decode's engine then
    contradicts — the handshake failure `_implicit_parallelism` exists to
    avoid, produced by `_implicit_parallelism` itself.

    The peer's own member is not available to correct it with, and not by
    oversight: the injection is rendered on the worker as this member starts,
    and prefill routinely starts before decode has been placed at all, so its
    `gpu_indexes` may not exist yet. A peer pinned to its own cards can provide
    a count from its selector. An unpinned peer uses the running member's
    count because both roles use the same auto-selection for the same model.
    """
    context: Dict[str, object] = {}
    running_role = getattr(instance, "role", None)
    for role in getattr(model, "roles", None) or []:
        name = getattr(role, "name", None)
        if not name:
            continue
        if name == running_role:
            fields = own_fields
        else:
            projected = role_effective_model(model, name)
            family = None
            if name in ("encoder", "prefill", "decode"):
                projected, family = _role_launch_model(
                    projected,
                    name,
                    resolve_role_backend,
                    backend_family=(
                        running_family
                        if get_backend(projected) == running_backend
                        else None
                    ),
                )
            # A peer spanning Workers needs an explicit parallelism because its
            # topology differs from the running member's allocation.
            borrows_from = None if _selector_spans_workers(role) else instance
            fields = _role_fields(
                projected,
                name,
                borrows_from,
                pinned_cards=_selector_cards_per_replica(role),
                is_vllm=family == BackendEnum.VLLM,
            )
        for field, value in fields.items():
            context[f"roles.{name}.{field}"] = value
    return context


def _role_fields(
    effective,
    role_name: Optional[str],
    instance=None,
    *,
    pinned_cards: Optional[int] = None,
    topology: Optional[ValidatedTopology] = None,
    is_vllm: bool = False,
) -> Dict[str, object]:
    """One role's referenceable fields, read off its effective Model.

    `pinned_cards` overrides what the running member's own cards would say, for
    the cross-role case where the role being described is not the one starting.
    `topology` is shared by references to the running role; peers use their spec.
    """
    fields: Dict[str, object] = {}
    role = None
    for candidate in getattr(effective, "roles", None) or []:
        if getattr(candidate, "name", None) == role_name:
            role = candidate
            break
    for field in _ROLE_SCALAR_FIELDS:
        value = getattr(role, field, None)
        if value is None:
            value = getattr(effective, field, None)
        if value is not None:
            fields[field] = _enum_value(value)

    fields.update(_declared_parallelism(effective, role_name, is_vllm=is_vllm))

    if topology is not None:
        fields.update(
            tensor_parallel_size=topology.tp,
            data_parallel_size=topology.dp,
            pipeline_parallel_size=topology.pp,
        )
    else:
        fields.update(
            _implicit_parallelism(
                fields, instance, role_name, pinned_cards=pinned_cards, is_vllm=is_vllm
            )
        )
    return fields


def _declared_parallelism(effective, role_name, *, is_vllm: bool) -> Dict[str, int]:
    if is_vllm:
        parallelism = parse_user_parallelism(
            vllm_placement_arguments(effective, role=role_name),
            last_wins=True,
            tokenized=True,
        )
        dimensions = {
            "tensor_parallel_size": parallelism.tp,
            "data_parallel_size": parallelism.dp,
            "pipeline_parallel_size": parallelism.pp,
            "prefill_context_parallel_size": parallelism.pcp,
        }
    else:
        dimensions = {
            field: find_int_parameter(effective.backend_parameters, aliases)
            for field, aliases in _PARALLELISM_ALIASES.items()
        }
    return {field: size for field, size in dimensions.items() if size is not None}


def _implicit_parallelism(
    declared: Dict[str, object],
    instance,
    role_name: Optional[str],
    *,
    pinned_cards: Optional[int] = None,
    is_vllm: bool = False,
) -> Dict[str, object]:
    """The parallelism a single-worker member has whether or not it says so.

    On one worker vLLM defaults TP to 1 when the role declares PP, DP, or a
    PCP greater than 1. Otherwise GPUStack derives TP from the assigned cards.
    With no data parallelism, the engine starts one DP rank.

    Why this is needed at all: the Ascend recipe's connector config carries
    *both* sides' parallelism, so without this a 1P1D whose roles declare none
    leaves `{{roles.prefill.data_parallel_size}}` in the launch and fails,
    forcing the user to write out parameters that only restate what the engine
    was going to do anyway.

    `pinned_cards` is how a role *other* than the running one gets its own
    answer: `instance` is the member that is starting, and its card count is
    only this role's when this role is the one starting. See
    `_cross_role_variables` for why a peer that pinned nothing still borrows it.

    Deliberately silent for a member spanning workers. There the shape decides
    dp and dpl, that decision happens further down the vLLM path, and guessing
    here would put a number in a Mooncake descriptor that the engine then
    contradicts — a pairing that fails at handshake, which is worse than the
    launch refusing.
    """
    if instance is None or (pinned_cards is None and _spans_workers(instance)):
        return {}

    out: Dict[str, object] = {}
    if "tensor_parallel_size" not in declared:
        cards = (
            pinned_cards
            if pinned_cards is not None
            else len(getattr(instance, "gpu_indexes", None) or [])
        )
        if is_vllm and (
            "pipeline_parallel_size" in declared
            or "data_parallel_size" in declared
            or declared.get("prefill_context_parallel_size", 1) > 1
        ):
            out["tensor_parallel_size"] = 1
        elif cards:
            out["tensor_parallel_size"] = cards
    if "data_parallel_size" not in declared:
        out["data_parallel_size"] = 1
    return out


def _spans_workers(instance) -> bool:
    servers = getattr(instance, "distributed_servers", None)
    return bool(servers and getattr(servers, "subordinate_workers", None))


def _render_tree(value: Any, variables: Dict[str, object], where: str) -> Any:
    """Render a connector descriptor in place, keeping its structure.

    The descriptor is JSON the engine parses, not a string GPUStack pastes, so
    a value that is nothing but a placeholder comes back as the type its
    source had — `kv_port` and `tp_size` are numbers in the config Ascend was
    measured running, and a quoted "8" is a different document.
    """
    if isinstance(value, str):
        if _WHOLE_PLACEHOLDER.fullmatch(value):
            source = variables.get(value[2:-2])
            if type(source) is int:
                return source
        return render(value, variables, context=where)
    if isinstance(value, dict):
        return {
            key: _render_tree(item, variables, f"{where}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_render_tree(item, variables, where) for item in value]
    return value


def _user_owns_kv_transfer_config(role: PDModeRole, effective) -> bool:
    """Whether the role's own parameters already carry `--kv-transfer-config`.

    vLLM reads the flag once and every source of it expands into a whole JSON
    document rather than a fragment, so two of them means argparse keeps one
    and the other is silently absent.

    A user-supplied flag is legitimate: the recipe's descriptor is seeded into
    the role's parameter list as an ordinary editable row, so setting it is the
    documented way to change it. Editing it wrongly breaks the group, and that
    is the user's to own.

    What must not happen is BOTH. So the injection drops its own descriptor
    when the user supplies one: one assembler owns the flag either way, and the
    user is the one who asked to be it.

    Only recipes carrying a connector descriptor are affected. SGLang's
    disaggregation is configured through its own flags and never collides.
    """
    if not role.connector:
        return False

    parameters = flatten_to_argv(getattr(effective, "backend_parameters", None) or [])
    return any(
        token.partition("=")[0].replace("_", "-") == KV_TRANSFER_CONFIG_FLAG
        for token in parameters
    )


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value
