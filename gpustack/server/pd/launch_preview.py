"""Build deterministic effective CLI launch previews for resolved PD roles.

The preview mirrors the effective command and arguments each Worker will launch
for a role, while omitting scheduling-dependent values (``{{worker_ip}}``,
``{{port}}``, ``{{ports.*}}``, ``{{model_path}}``, ``{{peer.*}}``,
``{{roles.*.tensor_parallel_size}}``, etc.) that cannot be known until
placement runs. No ``{{`` or ``{%`` template markers ever appear in the output.
"""

import json
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from gpustack_runtime.deployer.__utils__ import compare_versions

from gpustack.schemas.models import (
    BackendEnum,
    ModelSpecBase,
    RoleNameEnum,
    find_role,
    is_audio_model,
    is_image_or_video_model,
    is_omni_model,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan, PDResolvedRole
from gpustack.utils.command import (
    find_bool_parameter,
    find_parameter,
    flatten_to_argv,
    safe_split,
)
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE
from gpustack.utils.pd_router_command import (
    normalize_vllm_igw_policy,
    uses_vllm_igw_policy,
)
from gpustack.validation.pd.effective import argument_groups, suppressed_parameters

_PRUNE = object()

_SIMPLE_PLACEHOLDER = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_.]*)\}\}")
_WHOLE_PLACEHOLDER = re.compile(r"^\{\{([A-Za-z_][A-Za-z0-9_.]*)\}\}$")
_BARE_JSON_PLACEHOLDER = re.compile(
    r"(?<=[:\[,\s])(\{\{[A-Za-z_][A-Za-z0-9_.]*\}\})(?=\s*[,}\]])"
)
_JINJA_FOR_BLOCK = re.compile(r"\{%-?\s*for\b.*?\{%-?\s*endfor\s*-?%\}", re.DOTALL)
_JINJA_TAG = re.compile(r"\{%.*?%\}", re.DOTALL)
_ANY_EXPR = re.compile(r"\{\{.*?\}\}", re.DOTALL)

_MAX_LEN_KEYS = (
    "max_model_len",
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
    "model_max_length",
    "max_target_positions",
    "max_sequence_length",
    "max_seq_length",
    "seq_len",
)
_TEXT_CONFIG_PATHS = (
    ("llm_config",),
    ("text_config",),
    ("thinker_config", "text_config"),
    ("language_config",),
)
_DEFAULT_MAX_MODEL_LEN_CAP = 8192


def _has_template(text: str) -> bool:
    return "{{" in text or "{%" in text


def _version_at_least(version: Optional[str], minimum: str) -> bool:
    if not version:
        return False
    try:
        return compare_versions(version, minimum) >= 0
    except Exception:
        return False


def _render_static_text(text: str, variables: Dict[str, Any]) -> str:
    if "{{" not in text:
        return text

    def _replace(match: re.Match) -> str:
        key = match.group(1)
        if key in variables and variables[key] is not None:
            return str(variables[key])
        return match.group(0)

    return _SIMPLE_PLACEHOLDER.sub(_replace, text)


def _render_static_tree(value: Any, variables: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        whole = _WHOLE_PLACEHOLDER.match(value)
        if whole:
            key = whole.group(1)
            if key in variables and variables[key] is not None:
                return variables[key]
            return value
        return _render_static_text(value, variables)
    if isinstance(value, dict):
        return {
            _render_static_text(k, variables) if isinstance(k, str) else k: (
                _render_static_tree(v, variables)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_render_static_tree(item, variables) for item in value]
    return value


def _prune_json_dict(mapping: Dict[Any, Any]) -> Any:
    pruned: Dict[Any, Any] = {}
    for k, v in mapping.items():
        if isinstance(k, str) and _has_template(k):
            continue
        cleaned = _prune_json_value(v)
        if cleaned is not _PRUNE:
            pruned[k] = cleaned
    if mapping and not pruned:
        return _PRUNE
    return pruned


def _prune_json_value(value: Any) -> Any:
    if isinstance(value, str):
        return _PRUNE if _has_template(value) else value
    if isinstance(value, dict):
        return _prune_json_dict(value)
    if isinstance(value, list):
        pruned_list = [
            cleaned
            for item in value
            if (cleaned := _prune_json_value(item)) is not _PRUNE
        ]
        return _PRUNE if (value and not pruned_list) else pruned_list
    return value


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    stripped = raw.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    for candidate in (
        stripped,
        _BARE_JSON_PLACEHOLDER.sub(r'"\1"', stripped),
    ):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _prune_json_string(
    raw: str, variables: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:
    """Return ``(is_json_object, compact_json_or_none)`` after static render + prune."""
    rendered = _render_static_text(raw, variables)
    parsed = _parse_json_object(rendered)
    if parsed is None:
        return False, None
    resolved = _render_static_tree(parsed, variables)
    pruned = _prune_json_value(resolved)
    if pruned is _PRUNE or not isinstance(pruned, dict) or not pruned:
        return True, None
    return True, json.dumps(pruned, separators=(",", ":"))


def _clean_single_token_group(token: str, variables: Dict[str, Any]) -> List[str]:
    if "=" not in token:
        return [] if _has_template(token) else [token]
    key, _, raw_val = token.partition("=")
    if _has_template(key):
        return []
    is_json, compact = _prune_json_string(raw_val, variables)
    if is_json:
        return [f"{key}={compact}"] if compact is not None else []
    rendered_val = _render_static_text(raw_val, variables)
    return [] if _has_template(rendered_val) else [f"{key}={rendered_val}"]


def _clean_flag_group(group: List[str], variables: Dict[str, Any]) -> List[str]:
    if len(group) == 1:
        return _clean_single_token_group(group[0], variables)
    flag_tok, *values = group
    if _has_template(flag_tok):
        return []
    if len(values) == 1:
        is_json, compact = _prune_json_string(values[0], variables)
        if is_json:
            return [flag_tok, compact] if compact is not None else []
        rendered_val = _render_static_text(values[0], variables)
        return [] if _has_template(rendered_val) else [flag_tok, rendered_val]
    rendered_values = [_render_static_text(val, variables) for val in values]
    if any(_has_template(val) for val in rendered_values):
        return []
    return [flag_tok, *rendered_values]


def _clean_argument_groups(
    tokens: List[str],
    variables: Dict[str, Any],
    *,
    exclude_flags: Optional[Set[str]] = None,
) -> List[str]:
    excluded = exclude_flags or set()
    result: List[str] = []
    for flag, group in argument_groups(tokens, tokenized=True):
        if flag and flag in excluded:
            continue
        if not flag:
            result.extend(
                rendered
                for token in group
                if (rendered := _render_static_text(token, variables))
                and not _has_template(rendered)
            )
            continue
        result.extend(_clean_flag_group(group, variables))
    return result


def _split_command_template(command: str, variables: Dict[str, Any]) -> List[str]:
    stripped = command.strip()
    if not stripped:
        return []
    cleaned = _JINJA_FOR_BLOCK.sub(" ", stripped)
    cleaned = _JINJA_TAG.sub(" ", cleaned)
    cleaned = _render_static_text(cleaned, variables)
    # Collapse any remaining template expression (possibly with spaces/filters)
    # into a single marker token so safe_split never leaks stray expression words.
    cleaned = _ANY_EXPR.sub("{{_}}", cleaned)
    try:
        return safe_split(cleaned)
    except ValueError:
        return [tok for tok in cleaned.split() if tok]


def _disaggregation_scalar_variables(deployment: ModelSpecBase) -> Dict[str, Any]:
    disagg = deployment.disaggregation
    if disagg is None:
        return {}
    try:
        dumped = disagg.model_dump(mode="json")
    except Exception:
        return {}
    return {
        key: value
        for key, value in dumped.items()
        if value is not None and isinstance(value, (str, int, float, bool))
    }


def _resolved_connector_variable(plan: PDDeploymentPlan) -> Optional[str]:
    mode = plan.mode_spec
    if not mode.connector_variants:
        return None
    prefill_settings = mode.role("prefill")
    frozen = (
        (prefill_settings.connector or {}).get("kv_connector")
        if prefill_settings
        else None
    )
    if isinstance(frozen, str) and frozen in mode.connector_variants.values():
        return frozen
    if mode.default_connector_variant:
        return mode.connector_variants.get(mode.default_connector_variant)
    return None


def _static_preview_variables(
    plan: PDDeploymentPlan,
    deployment: ModelSpecBase,
) -> Dict[str, Any]:
    variables = _disaggregation_scalar_variables(deployment)
    if deployment.name:
        variables["model_name"] = deployment.name
    lease = plan.mode_spec.kv_lease
    if lease is not None and lease.settable and lease.param:
        value = (
            lease.gpustack_default
            if lease.gpustack_default is not None
            else lease.engine_default
        )
        if value is not None:
            variables[lease.param] = value
    connector = _resolved_connector_variable(plan)
    if connector is not None:
        variables["pd_connector"] = connector
    return variables


def _is_positive_finite_number(value: Any) -> bool:
    return (type(value) is int and value > 0) or (
        type(value) is float and math.isfinite(value) and value > 0
    )


def _get_field(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _select_text_subconfig(obj: Any) -> Any:
    for path in _TEXT_CONFIG_PATHS:
        candidate = obj
        for key in path:
            candidate = _get_field(candidate, key)
            if candidate is None:
                break
        if candidate is not None and not (
            isinstance(candidate, dict) and not candidate
        ):
            return candidate
    return obj


def _apply_rope_scaling(declared_length: int, rope_scaling: Any) -> int:
    if not isinstance(rope_scaling, dict):
        return declared_length
    rope_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
    if not isinstance(rope_type, str) or rope_type not in {"linear", "dynamic", "yarn"}:
        return declared_length
    factor = rope_scaling.get("factor")
    base_length = (
        rope_scaling.get("original_max_position_embeddings")
        if rope_type == "yarn"
        else declared_length
    )
    if not _is_positive_finite_number(factor) or not _is_positive_finite_number(
        base_length
    ):
        return declared_length
    try:
        scaled = base_length * factor
    except OverflowError:
        return declared_length
    if not _is_positive_finite_number(scaled) or scaled < 1:
        return declared_length
    return int(scaled)


def _extract_max_model_len(obj: Any) -> Optional[int]:
    if obj is None:
        return None
    primary = _select_text_subconfig(obj)
    for target in (primary, obj) if primary is not obj else (obj,):
        derived = float("inf")
        for key in _MAX_LEN_KEYS:
            value = _get_field(target, key)
            if _is_positive_finite_number(value) and value >= 1:
                derived = min(derived, value)
        if derived != float("inf"):
            return _apply_rope_scaling(int(derived), _get_field(target, "rope_scaling"))
    return None


def _known_max_model_len(
    deployment: ModelSpecBase, model_config: Any = None
) -> Optional[int]:
    for source in (model_config, deployment.meta):
        length = _extract_max_model_len(source)
        if length is not None:
            return length
    return None


def _normalized_flag_set(tokens: List[str]) -> Set[str]:
    return {flag for flag, _ in argument_groups(tokens, tokenized=True) if flag}


def _engine_command_prefix(
    resolved: PDResolvedRole,
    raw_run_tokens: List[str],
    variables: Dict[str, Any],
) -> List[str]:
    if resolved.backend == BackendEnum.VLLM.value:
        default_prefix = ["vllm", "serve"]
    elif resolved.backend == BackendEnum.SGLANG.value:
        default_prefix = ["python3", "-m", "sglang.launch_server"]
    else:
        default_prefix = []

    if resolved.entrypoint:
        return [
            rendered
            for token in resolved.entrypoint
            if (rendered := _render_static_text(token, variables))
            and not _has_template(rendered)
        ]
    if raw_run_tokens:
        first = raw_run_tokens[0]
        if default_prefix and (first.startswith("-") or _has_template(first)):
            return list(default_prefix)
        return []
    return list(default_prefix)


def _vllm_platform_args(
    resolved: PDResolvedRole,
    deployment: ModelSpecBase,
    check_tokens: List[str],
    check_flags: Set[str],
    known_max_len: Optional[int],
) -> List[str]:
    args: List[str] = []
    omni = is_omni_model(deployment, BackendEnum.VLLM)
    if omni and not find_bool_parameter(check_tokens, ["omni"], tokenized=True):
        args.append("--omni")
    if (
        not omni
        and not is_audio_model(deployment)
        and "--max-model-len" not in check_flags
        and known_max_len is not None
        and known_max_len > _DEFAULT_MAX_MODEL_LEN_CAP
    ):
        args.extend(["--max-model-len", str(_DEFAULT_MAX_MODEL_LEN_CAP)])
    if (
        _version_at_least(resolved.backend_version, "0.16.0")
        and find_parameter(
            check_tokens, ["disable-access-log-for-endpoints"], tokenized=True
        )
        is None
    ):
        args.extend(["--disable-access-log-for-endpoints", "/metrics"])
    if _version_at_least(resolved.backend_version, "0.9.0.1") and not (
        find_bool_parameter(
            check_tokens,
            ["enable-prompt-tokens-details", "no-enable-prompt-tokens-details"],
            tokenized=True,
        )
    ):
        args.append("--enable-prompt-tokens-details")
    return args


def _sglang_platform_args(
    resolved: PDResolvedRole,
    check_tokens: List[str],
    check_flags: Set[str],
    known_max_len: Optional[int],
) -> List[str]:
    args: List[str] = []
    if (
        "--context-length" not in check_flags
        and known_max_len is not None
        and known_max_len > _DEFAULT_MAX_MODEL_LEN_CAP
    ):
        args.extend(["--context-length", str(_DEFAULT_MAX_MODEL_LEN_CAP)])
    if (
        find_parameter(check_tokens, ["enable-metrics"], tokenized=True) is None
        and not find_bool_parameter(check_tokens, ["enable-metrics"], tokenized=True)
        and not (resolved.env or {}).get("GPUSTACK_DISABLE_METRICS")
    ):
        args.append("--enable-metrics")
    if (
        _version_at_least(resolved.backend_version, "0.5.8.post1")
        and find_parameter(
            check_tokens, ["uvicorn-access-log-exclude-prefixes"], tokenized=True
        )
        is None
    ):
        args.extend(["--uvicorn-access-log-exclude-prefixes", "/metrics"])
    if _version_at_least(resolved.backend_version, "0.3.4") and not (
        find_bool_parameter(check_tokens, ["enable-cache-report"], tokenized=True)
    ):
        args.append("--enable-cache-report")
    return args


def _connector_preview_args(
    plan: PDDeploymentPlan,
    role_name: str,
    variables: Dict[str, Any],
    excluded_flags: Set[str],
) -> List[str]:
    settings = plan.mode_spec.role(role_name)
    connector = settings.connector if settings else None
    if not connector or "--kv-transfer-config" in excluded_flags:
        return []
    resolved_connector = _render_static_tree(connector, variables)
    pruned = _prune_json_value(resolved_connector)
    if pruned is _PRUNE or not isinstance(pruned, dict) or not pruned:
        return []
    return ["--kv-transfer-config", json.dumps(pruned, separators=(",", ":"))]


def _build_engine_preview(
    role_name: str,
    resolved: PDResolvedRole,
    plan: PDDeploymentPlan,
    deployment: ModelSpecBase,
    variables: Dict[str, Any],
    model_config: Any,
) -> List[str]:
    if resolved.backend_family:
        # Keep the image selector and backend name on the original plan.
        resolved = resolved.model_copy(
            update={'backend': resolved.backend_family, 'backend_version': None}
        )
    backend = resolved.backend
    suppressed = suppressed_parameters(find_role(deployment, role_name))

    raw_run_tokens = (
        _split_command_template(resolved.run_command, variables)
        if resolved.run_command
        else []
    )
    prefix = _engine_command_prefix(resolved, raw_run_tokens, variables)
    run_args = _clean_argument_groups(raw_run_tokens, variables)

    backend_tokens = resolved.backend_parameters
    excluded_pd = (
        suppressed
        | _normalized_flag_set(backend_tokens)
        | _normalized_flag_set(raw_run_tokens)
    )

    pd_args = _clean_argument_groups(
        flatten_to_argv(resolved.required_args or []),
        variables,
        exclude_flags=excluded_pd,
    )
    pd_args.extend(_connector_preview_args(plan, role_name, variables, excluded_pd))
    cleaned_backend_args = _clean_argument_groups(backend_tokens, variables)

    check_tokens = [*run_args, *pd_args, *cleaned_backend_args]
    check_flags = _normalized_flag_set(check_tokens)
    known_max_len = _known_max_model_len(deployment, model_config)

    if backend == BackendEnum.VLLM.value:
        platform_args = _vllm_platform_args(
            resolved, deployment, check_tokens, check_flags, known_max_len
        )
    elif backend == BackendEnum.SGLANG.value:
        platform_args = _sglang_platform_args(
            resolved, check_tokens, check_flags, known_max_len
        )
    else:
        platform_args = []

    preview = [*prefix, *run_args, *platform_args, *pd_args, *cleaned_backend_args]

    if (
        deployment.name
        and backend in (BackendEnum.VLLM.value, BackendEnum.SGLANG.value)
        and not (
            backend == BackendEnum.SGLANG.value and is_image_or_video_model(deployment)
        )
        and "--served-model-name" not in _normalized_flag_set(preview)
    ):
        preview.extend(["--served-model-name", deployment.name])

    return preview


def _build_router_preview(
    resolved: PDResolvedRole,
    plan: PDDeploymentPlan,
    deployment: ModelSpecBase,
    variables: Dict[str, Any],
) -> List[str]:
    router_spec = plan.mode_spec.router
    suppressed = suppressed_parameters(find_role(deployment, RoleNameEnum.ROUTER.value))

    prefix = _clean_argument_groups(resolved.entrypoint or [], variables)

    backend_tokens = resolved.backend_parameters
    cleaned_backend_args = _clean_argument_groups(backend_tokens, variables)

    # MindIE-Motor renders coordinator.json rather than taking CLI connection/peer flags.
    if router_spec is not None and router_spec.adapter == "motor_v1":
        return [*prefix, *cleaned_backend_args]

    overridden = suppressed | _normalized_flag_set(backend_tokens)
    run_args = (
        _clean_argument_groups(
            _split_command_template(resolved.run_command, variables),
            variables,
            exclude_flags=overridden,
        )
        if resolved.run_command
        else []
    )
    run_flags = _normalized_flag_set(run_args)
    required_args = _clean_argument_groups(
        flatten_to_argv(resolved.required_args or []),
        variables,
        exclude_flags=overridden | run_flags,
    )
    peer_args = _clean_argument_groups(
        flatten_to_argv(resolved.peer_defaults or []),
        variables,
        exclude_flags=overridden | run_flags | _normalized_flag_set(required_args),
    )

    body_args = [*run_args, *required_args, *peer_args]
    if uses_vllm_igw_policy(plan.mode_spec.name, body_args + cleaned_backend_args):
        explicit_policy = any(
            name == "--policy"
            for name, _ in argument_groups(
                body_args + cleaned_backend_args, tokenized=True
            )
        )
        body_args, cleaned_backend_args = normalize_vllm_igw_policy(
            body_args, cleaned_backend_args
        )
        if any(
            name == "--policy"
            for name, _ in argument_groups(cleaned_backend_args, tokenized=True)
        ) or any(
            name == "--policy"
            for name, _ in argument_groups(backend_tokens, tokenized=True)
        ):
            cleaned_backend_args += body_args[-2:]
            del body_args[-2:]
        elif "--policy" in suppressed and not explicit_policy:
            del body_args[-2:]

    return [*prefix, *body_args, *cleaned_backend_args]


def _build_conductor_preview(
    resolved: PDResolvedRole,
    variables: Dict[str, Any],
) -> List[str]:
    prefix = _clean_argument_groups(resolved.entrypoint or [], variables)
    cleaned_backend_args = _clean_argument_groups(
        resolved.backend_parameters, variables
    )
    return [*prefix, *cleaned_backend_args]


def build_role_launch_preview(
    role_name: str,
    resolved: PDResolvedRole,
    plan: PDDeploymentPlan,
    deployment: ModelSpecBase,
    *,
    model_config: Any = None,
) -> List[str]:
    """Compute the deterministic launch CLI argv preview for one resolved role."""
    variables = _static_preview_variables(plan, deployment)
    if role_name == RoleNameEnum.ROUTER.value:
        return _build_router_preview(resolved, plan, deployment, variables)
    if role_name == KV_CONDUCTOR_ROLE:
        return _build_conductor_preview(resolved, variables)
    return _build_engine_preview(
        role_name, resolved, plan, deployment, variables, model_config
    )


def populate_pd_launch_previews(
    plan: PDDeploymentPlan,
    deployment: ModelSpecBase,
    *,
    model_config: Any = None,
) -> None:
    """Populate ``launch_preview`` on every role in ``plan.roles``."""
    for role_name, resolved in plan.roles.items():
        resolved.launch_preview = build_role_launch_preview(
            role_name,
            resolved,
            plan,
            deployment,
            model_config=model_config,
        )
