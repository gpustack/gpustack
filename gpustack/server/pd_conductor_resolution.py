"""Resolve the launch contract of an explicitly configured CPU Conductor."""

import re
import shlex
from typing import Dict, List

from gpustack.schemas.inference_backend import (
    KV_CONDUCTOR_BACKEND,
    KV_CONDUCTOR_TUNING,
    KV_CONDUCTOR_VERSION,
    InferenceBackend,
    is_built_in_kv_conductor,
    is_kv_conductor_backend,
)
from gpustack.schemas.models import ModelSpecBase, RoleResources, RoleSpec
from gpustack.schemas.pd_mode_resolution import PDImageArtifact, PDResolvedRole
from gpustack.utils.motor_kv_conductor import (
    KV_CONDUCTOR_CPU_ENV,
    KV_CONDUCTOR_ROLE,
    kv_conductor_role_plan,
)
from gpustack.utils.template import placeholders
from gpustack.validation.pd.effective import (
    PDRoleConflict,
    argument_groups,
    resolve_environment,
    resolve_parameters,
)

_CONDUCTOR_BINDINGS = {'--host': '{{worker_ip}}', '--port': '{{port}}'}


def _conductor_invalid(code: str, message: str, setting: str) -> PDRoleConflict:
    return PDRoleConflict(code, message, KV_CONDUCTOR_ROLE, setting)


def _conductor_arguments(
    argv: List[str], *, native: bool, editable: bool, setting: str
) -> List[str]:
    """Check the CPU service contract and remove only generated bind templates."""
    result = []
    seen = set()
    for flag, tokens in argument_groups(argv, tokenized=True):
        flag = '--port' if flag == '-p' else flag
        if not flag and editable:
            raise _conductor_invalid(
                'conductor_argument_invalid',
                'KV Conductor parameters must begin with an option.',
                setting,
            )
        if flag in _CONDUCTOR_BINDINGS:
            value = tokens[0].partition('=')[2] if len(tokens) == 1 else tokens[1]
            if value != _CONDUCTOR_BINDINGS[flag] or len(tokens) > 2 or flag in seen:
                raise _conductor_invalid(
                    'conductor_binding_managed',
                    f'KV Conductor {flag} must use {_CONDUCTOR_BINDINGS[flag]}.',
                    setting,
                )
        else:
            if any(token.startswith('-p') for token in tokens):
                raise _conductor_invalid(
                    'conductor_binding_managed',
                    'KV Conductor port is assigned by GPUStack.',
                    setting,
                )
            if any(placeholders(token) for token in tokens) or flag == '--':
                raise _conductor_invalid(
                    'conductor_argument_invalid',
                    'KV Conductor arguments must use literal values.',
                    setting,
                )
            if editable and native and flag not in KV_CONDUCTOR_TUNING:
                raise _conductor_invalid(
                    'conductor_argument_unsupported',
                    f'The built-in KV Conductor does not support {flag}.',
                    setting,
                )
            if flag in KV_CONDUCTOR_TUNING:
                _, equals, inline = tokens[0].partition('=')
                value = inline if equals else tokens[1] if len(tokens) == 2 else ''
                if (
                    flag in seen
                    or len(tokens) != (1 if equals else 2)
                    or not re.fullmatch(r'[0-9]{1,20}', value)
                    or not 0 < int(value) < 2**64
                ):
                    raise _conductor_invalid(
                        'conductor_argument_invalid',
                        f'KV Conductor {flag} requires one positive integer.',
                        setting,
                    )
            result.extend(tokens)
        seen.add(flag)
    return result


def configured_conductor_plan(
    deployment: ModelSpecBase,
    role: RoleSpec,
    backends: Dict[str, InferenceBackend],
) -> PDResolvedRole:
    plan = kv_conductor_role_plan('linux/arm64')
    backend_name = role.backend or KV_CONDUCTOR_BACKEND
    backend = backends.get(backend_name)
    native = is_built_in_kv_conductor(backend_name) and (
        role.backend_version in (None, KV_CONDUCTOR_VERSION)
        and not role.image_name
        and not role.run_command
    )
    raw_image = backend_name == 'Custom' or bool(role.image_name)
    if raw_image and (
        not role.image_name or not role.image_name.strip() or role.backend_version
    ):
        raise _conductor_invalid(
            'conductor_image_invalid',
            'Choose a KV Conductor image or pin a backend version.',
            'image_name',
        )

    if (
        not native
        and not raw_image
        and (
            backend is None
            or backend.enabled is False
            or not is_kv_conductor_backend(backend_name, backend.version_configs)
        )
    ):
        raise _conductor_invalid(
            'conductor_backend_unavailable',
            'Select an available KV Conductor backend.',
            'backend',
        )

    config = None
    version = KV_CONDUCTOR_VERSION if native else None
    if not raw_image and backend is not None:
        version = backend.resolve_target_version(
            role.backend_version or (KV_CONDUCTOR_VERSION if native else None)
        )
        config = backend.version_configs.root.get(version)
        if config is None or config.kv_conductor is None:
            raise _conductor_invalid(
                'conductor_version_unavailable',
                'Select an available KV Conductor version.',
                'backend_version',
            )

    if raw_image:
        plan.backend = 'Custom'
        plan.backend_version = None
        plan.image_name = role.image_name
        plan.artifact = PDImageArtifact(
            image_name=role.image_name, platform=plan.artifact.platform
        )
        plan.image_source = 'role'
    elif not native:
        plan.backend = backend_name
        plan.backend_version = version
        plan.image_name = config.image_name
        plan.artifact = PDImageArtifact(
            image_name=config.image_name, platform=config.kv_conductor.platform
        )
        plan.image_source = 'backend_version'

    command = role.run_command or (
        (
            config.run_command
            or config.entrypoint
            or backend.default_run_command
            or backend.default_entrypoint
        )
        if config is not None
        else None
    )
    if command:
        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            raise _conductor_invalid(
                'conductor_command_invalid', str(exc), 'run_command'
            ) from exc
        if not tokens or tokens[0].startswith('-') or placeholders(tokens[0]):
            raise _conductor_invalid(
                'conductor_command_invalid',
                'KV Conductor requires an executable command.',
                'run_command',
            )
        plan.entrypoint = _conductor_arguments(
            tokens, native=False, editable=False, setting='run_command'
        )
        plan.run_command = command
        plan.command_source = 'role' if role.run_command else 'backend_version'
    elif not (native or raw_image):
        raise _conductor_invalid(
            'conductor_command_required',
            'The KV Conductor backend version requires an executable command.',
            'run_command',
        )

    # A Conductor never inherits the engine's arguments or environment.
    isolated = role.model_copy(
        update={
            'backend_parameters': role.backend_parameters or [],
            'env_mode': 'replace',
        }
    )
    defaults = (
        config.default_backend_param
        if config and config.default_backend_param is not None
        else (
            backend.default_backend_param
            if backend and not raw_image
            else (
                [f'{flag} {value}' for flag, value in KV_CONDUCTOR_TUNING.items()]
                if native
                else []
            )
        )
    )
    argv, sources = resolve_parameters(
        isolated,
        deployment,
        defaults=defaults or [],
        default_source=(
            'backend_version'
            if config and config.default_backend_param is not None
            else 'backend_default'
        ),
        required={},
    )
    plan.backend_parameters = _conductor_arguments(
        argv, native=native, editable=True, setting='backend_parameters'
    )
    plan.parameter_sources = {
        flag: source
        for flag, source in sources.items()
        if flag not in ('--host', '--port', '-p')
    }
    plan.env, plan.env_sources = resolve_environment(
        isolated,
        deployment,
        backend=(backend.default_env or {}) if backend and not raw_image else {},
        version=(config.env or {}) if config else {},
        required={},
    )
    if any(
        key in KV_CONDUCTOR_CPU_ENV
        or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key)
        or '\x00' in value
        or placeholders(value)
        for key, value in plan.env.items()
    ):
        raise _conductor_invalid(
            'conductor_env_invalid',
            'KV Conductor requires literal environment values and cannot override CPU isolation settings.',
            'env',
        )
    resources = role.resources
    if resources is not None:
        plan.resources = RoleResources(
            cpu=resources.cpu if resources.cpu is not None else plan.resources.cpu,
            memory=(
                resources.memory
                if resources.memory is not None
                else plan.resources.memory
            ),
        )
    plan.common_parameters = (
        config.common_parameters
        if config and config.common_parameters is not None
        else backend.common_parameters if backend and not raw_image else []
    ) or []
    return plan
