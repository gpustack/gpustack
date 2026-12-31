"""Validate and compose the inputs that contribute to a resolved PD role."""

import re
import shlex
from typing import Dict, List, Optional, Set, Tuple

from gpustack.schemas.models import ModelSpecBase, RoleSpec, role_effective_env
from gpustack.schemas.pd_mode_resolution import PDResolutionReason
from gpustack.utils.command import flatten_to_argv, is_parameter_key

NIXL_SIDE_CHANNEL_ENV = (
    'VLLM_NIXL_SIDE_CHANNEL_HOST',
    'VLLM_NIXL_SIDE_CHANNEL_PORT',
)
NIXL_DEVICE_ENV = 'UCX_NET_DEVICES'


class PDRoleConflict(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        role: str,
        setting: Optional[str] = None,
        params: Optional[Dict[str, str]] = None,
    ):
        super().__init__(code, message, role, setting, params)
        self.reason = PDResolutionReason(
            code=code, message=message, role=role, setting=setting, params=params
        )

    def __str__(self) -> str:
        return self.reason.message


def argument_groups(
    parameters: List[str], *, tokenized: bool = False
) -> List[Tuple[str, List[str]]]:
    """Keep parameter values atomic, including options with multiple values."""
    groups = []
    for token in parameters if tokenized else flatten_to_argv(parameters):
        if is_parameter_key(token):
            groups.append((_normalize_flag(token.partition('=')[0]), [token]))
        elif groups:
            groups[-1][1].append(token)
        else:
            groups.append(('', [token]))
    return groups


def _normalize_flag(flag: str) -> str:
    flag = flag.strip().replace('_', '-')
    return flag if flag.startswith('-') else f'--{flag}'


def suppressed_parameters(role: Optional[RoleSpec]) -> Set[str]:
    defaults = getattr(role, 'default_suppressions', None)
    return {
        _normalize_flag(flag)
        for flag in (defaults.backend_parameters if defaults else [])
    }


def suppressed_environment(role: Optional[RoleSpec]) -> Set[str]:
    defaults = getattr(role, 'default_suppressions', None)
    return set(defaults.env if defaults else [])


def overridden_parameters(role: Optional[RoleSpec]) -> Set[str]:
    """Parameters whose value or absence the role explicitly requests."""
    return suppressed_parameters(role) | {
        flag
        for flag, _ in argument_groups(getattr(role, 'backend_parameters', None) or [])
        if flag
    }


def resolve_parameters(
    role: RoleSpec,
    model: ModelSpecBase,
    *,
    defaults: List[str],
    default_source: str,
    required: Dict[str, str],
    recipe_defaults: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Compose optional defaults and user argv without duplicating options."""
    suppressed = suppressed_parameters(role)
    role_parameters = role.backend_parameters
    if role.name == 'router' or role_parameters is not None:
        user_parameters = role_parameters
        source = 'role'
    else:
        user_parameters = model.backend_parameters
        source = 'deployment'
    user_groups = argument_groups(user_parameters or [])
    user_keys = {name for name, _ in user_groups if name}
    authored_defaults = argument_groups(defaults)
    authored_names = {name for name, _ in authored_defaults if name}
    available_defaults = [
        (name, tokens, 'recipe')
        for name, tokens in argument_groups(recipe_defaults or [])
        if name not in authored_names
    ] + [(name, tokens, default_source) for name, tokens in authored_defaults]
    default_groups = [
        (name, tokens, origin)
        for name, tokens, origin in available_defaults
        if name not in suppressed and name not in user_keys and name not in required
    ]
    return (
        [token for _, tokens, _ in default_groups for token in tokens]
        + [token for _, tokens in user_groups for token in tokens],
        {
            **{name: origin for name, _, origin in default_groups if name},
            **{
                flag: source
                for flag, source in required.items()
                if flag not in suppressed
            },
            **{name: source for name in user_keys},
        },
    )


def _quote_parameter_part(value: str) -> str:
    # Break adjacency to embedded JSON so safe_split cannot mask shell
    # escapes inside the value.
    return ''.join(
        shlex.quote(part) for part in re.split(r"(?<=[=\s])(?=[{\[])", value)
    )


def role_parameter_rows(argv: List[str]) -> List[str]:
    """Project resolved argv back into the editable rows expected by RoleSpec."""
    rows = []
    for flag, tokens in argument_groups(argv, tokenized=True):
        if not flag:
            rows.extend(tokens)
            continue
        head, *values = tokens
        key, sep, value = head.partition('=')
        # Keep the leading dash visible to flatten_to_argv.
        head = '-' + _quote_parameter_part(key[1:])
        if sep:
            head += '=' + _quote_parameter_part(value)
        # A standalone operand row is stripped or dropped if empty. Quote
        # these operands together with their option to preserve the exact argv.
        if any(not v or v != v.strip() for v in values):
            rows.append(' '.join([head, *map(_quote_parameter_part, values)]))
        else:
            rows.extend([head, *values])
    return rows


def resolve_environment(
    role: RoleSpec,
    model: ModelSpecBase,
    *,
    backend: Dict[str, str],
    version: Dict[str, str],
    required: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Apply optional suppression, preserving an explicit user value."""
    suppressed = suppressed_environment(role)
    user_env = role_effective_env(role, model.env) or {}
    values = {}
    sources = {}
    for source, items in [('backend_default', backend), ('backend_version', version)]:
        for key, value in items.items():
            if key not in suppressed and key not in required:
                values[key], sources[key] = value, source
    sources.update({key: 'recipe' for key in required if key not in suppressed})
    for key, value in user_env.items():
        values[key] = value
        sources[key] = 'role' if key in (role.env or {}) else 'deployment'
    return values, sources
