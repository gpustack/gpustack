"""Resolve a PD role's backend, artifact and launch defaults."""

import json
import re
import shlex
from pathlib import PurePosixPath
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from gpustack_runner.runner import Runner

from gpustack.schemas.inference_backend import (
    InferenceBackend,
    VersionConfig,
    is_built_in_pd_router,
)
from gpustack.schemas.models import (
    BackendEnum,
    ModelSpecBase,
    RoleSpec,
    get_backend,
    role_backend_field,
)
from gpustack.schemas.pd_mode_resolution import (
    PDBundleArtifact,
    PDDependencyProbe,
    PDImageArtifact,
    PDResolutionReason,
    PDResolvedRole,
    VLLM_KV_EVENT_WRAPPER,
)
from gpustack.schemas.pd_modes import (
    PDMode,
    PDPortSpec,
    PDPortScopeEnum,
    PDRecipe,
    PDRouter,
    matches_vllm_stock_kv_router_version,
)
from gpustack.schemas.role_images import (
    EngineCoordinate,
    NoCompatibleRoleImage,
    RoleImageCatalog,
    RoleImageSelection,
)
from gpustack.utils.command import safe_split
from gpustack.utils.sglang_port_layout import sglang_kv_event_parallelism
from gpustack.utils.motor_kv_conductor import (
    MOTOR_ENTRYPOINT,
    MOTOR_IMAGE_PLATFORM,
    MOTOR_PROGRAM_VERSION,
    is_known_motor_image,
)
from gpustack.utils.pd_router_command import (
    is_router_command_template,
    validate_router_command_template,
)
from gpustack.utils.pd_router_membership import router_peer_defaults
from gpustack.utils.pd_router_launch import (
    LEGACY_NATIVE_VLLM_ROUTER_VERSION,
    NATIVE_VLLM_ROUTER_AMD64_IMAGE,
    NATIVE_VLLM_ROUTER_VERSION,
    UPSTREAM_NATIVE_VLLM_ROUTER_AMD64_IMAGE,
    native_vllm_router_image_version,
)
from gpustack.utils.inference_backend import (
    backend_family_from_definition,
    version_config_frameworks,
)
from gpustack.utils.version import version_in_range
from gpustack.validation.pd.effective import (
    PDRoleConflict,
    argument_groups,
    overridden_parameters,
    resolve_environment,
    resolve_parameters,
    suppressed_environment,
    suppressed_parameters,
)

_ROUTER_DEPENDENCIES = {
    'vLLM Router': 'vllm-router',
    'MindIE-Motor': 'motor',
    'SGLang Model Gateway': 'sglang-router',
    'sgl-router': 'sgl-router',
}
_CONNECTOR_DEPENDENCIES = {
    'NIXL': {'nixl', 'nixl-cu12', 'nixl-cu13'},
    'Mooncake': {'mooncake-transfer-engine'},
    'Ascend Mooncake': {'mooncake-transfer-engine', 'mooncake-transfer-engine-npu'},
}
_SGLANG_NATIVE_ROUTER_FLAGS = {
    '--host',
    '--port',
    '--model-id',
    '--no-tokenizer',
    '--worker-urls',
}
_SGLANG_KV_EVENT_ROUTER_FLAGS = _SGLANG_NATIVE_ROUTER_FLAGS | {
    '--tokenizer-path',
    '--chat-routing',
    '--policy',
}
_SGLANG_NATIVE_ROUTER_VERSION = '0.1.0'
_SGLANG_PACKAGED_ROUTER_FLAGS = _SGLANG_NATIVE_ROUTER_FLAGS | {
    '--cache-affinity-min-matched-tokens',
    '--chat-routing',
    '--dp-aware',
    '--policy',
    '--tokenizer-path',
}


_VLLM_DISCOVERY_SHIM = "gpustack-kv-event-sources"
_VLLM_EVENT_ENGINE_FLAGS = ("kv_events", "kv_event_discovery")
_VLLM_SCALE_OUT_FLAG = '--enable-scale-out'
_VLLM_HASH_ALGORITHM_FLAG = '--prefix-caching-hash-algo'
_VLLM_EVENT_CONFIG_FLAG = '--kv-events-config'
_VLLM_FULL_HASH_ENV = 'VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES'
_VLLM_EVENT_REPLAY_PORT = 'kv_events_replay'
_VLLM_STOCK_EVENT_DISCOVERY_VERSIONS = '>=0.31.0'
_VLLM_EVENT_ROUTER_FLAGS = frozenset({"--enable-igw", "--pd-kv-events"})
_VLLM_EPD_EVENT_ROUTER_FLAGS = frozenset({'--epd-config', '--pd-kv-events'})
_VLLM_NATIVE_ROUTER_PACKAGE = 'vllm-router-native'
_VLLM_NATIVE_ROUTER_ENTRYPOINT = '/usr/local/bin/vllm-router'
_VLLM_PACKAGED_ROUTER_FLAGS = _VLLM_EVENT_ROUTER_FLAGS | {
    '--decode',
    '--epd-config',
    '--prefill',
}
_VLLM_NATIVE_ROUTER_VERSIONS = frozenset(
    {NATIVE_VLLM_ROUTER_VERSION, LEGACY_NATIVE_VLLM_ROUTER_VERSION}
)
_NATIVE_PACK_ROUTER_DEPENDENCIES = {
    'vllm-router': _VLLM_NATIVE_ROUTER_PACKAGE,
    'sgl-router': 'sgl-router',
}
_PACK_PLATFORM = re.compile(r'linux/(amd64|arm64)(/v[1-9][0-9]*)?')


def _standalone_router_artifact(image: str, platform: Optional[str]) -> PDImageArtifact:
    """Attach known platform and entrypoint evidence to a Router image."""
    if is_known_motor_image(image) and (
        platform is None or platform.startswith(MOTOR_IMAGE_PLATFORM)
    ):
        return PDImageArtifact(
            image_name=image,
            platform=MOTOR_IMAGE_PLATFORM,
            bundles=[
                PDBundleArtifact(
                    name="motor",
                    version=MOTOR_PROGRAM_VERSION,
                    entrypoint=MOTOR_ENTRYPOINT[0],
                    args=list(MOTOR_ENTRYPOINT[1:]),
                    launch_mode="python_module",
                    cli_flags=[],
                )
            ],
        )
    version = native_vllm_router_image_version(image)
    if version is None:
        return PDImageArtifact(image_name=image)
    reference = image.removeprefix('docker.io/')
    if platform:
        platform = "/".join(platform.split("/")[:2])
    if version == LEGACY_NATIVE_VLLM_ROUTER_VERSION:
        if platform not in ("linux/amd64", "linux/arm64"):
            return PDImageArtifact(image_name=image)
    elif reference in (
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
        UPSTREAM_NATIVE_VLLM_ROUTER_AMD64_IMAGE,
    ):
        if platform not in (None, 'linux/amd64'):
            raise PDRoleConflict(
                'router_image_platform_mismatch',
                f'The selected Router image requires linux/amd64, got {platform}.',
                'router',
                'image_name',
                params={'platform': str(platform)},
            )
        platform = 'linux/amd64'
    return PDImageArtifact(
        image_name=image,
        platform=platform,
        bundles=[
            PDBundleArtifact(
                name="vllm-router",
                version=version,
                entrypoint=_VLLM_NATIVE_ROUTER_ENTRYPOINT,
                launch_mode="native_binary",
                cli_flags=[
                    "--enable-igw",
                    "--epd-config",
                    "--prefill",
                    "--decode",
                    "--pd-kv-events",
                ],
            )
        ],
    )


def _artifact(runner: Runner) -> PDImageArtifact:
    probe = getattr(runner, 'dependency_probe', None)
    bundles = getattr(runner, 'bundles', None)
    return PDImageArtifact(
        image_name=runner.docker_image,
        platform=runner.platform,
        manifest_digest=getattr(runner, 'image_manifest_digest', None),
        index_digest=getattr(runner, 'image_index_digest', None),
        dependencies=runner.dependencies or {},
        dependency_probe=(
            PDDependencyProbe.model_validate(probe, from_attributes=True)
            if probe is not None
            else None
        ),
        bundles=(
            [
                PDBundleArtifact.model_validate(bundle, from_attributes=True)
                for bundle in bundles
            ]
            if bundles is not None
            else None
        ),
    )


def _has_vllm_discovery_evidence(artifact: Optional[PDImageArtifact]) -> bool:
    if not artifact or artifact.dependencies.get(_VLLM_DISCOVERY_SHIM) != "1.0.0":
        return False
    probe = artifact.dependency_probe
    if probe is None:
        return True
    return bool(
        probe.schema_version == 1
        and probe.status == "complete"
        and probe.platform == artifact.platform
        and _VLLM_DISCOVERY_SHIM in probe.checked
    )


def connector_dependencies_confirmed(
    role: PDResolvedRole, transport: Optional[str]
) -> Optional[bool]:
    """Return a negative result only for a probe of the exact platform image."""
    required = _CONNECTOR_DEPENDENCIES.get(transport)
    artifact = role.artifact
    if not required:
        return True
    if artifact and required & artifact.dependencies.keys():
        return True
    probe = artifact.dependency_probe if artifact else None
    if (
        probe
        and probe.status == 'complete'
        and probe.schema_version == 1
        and probe.platform == artifact.platform
        and required <= set(probe.checked)
    ):
        return False
    return None


def _unambiguous_runner(matches: List[Runner], role: RoleSpec) -> Optional[Runner]:
    identities = {
        (
            runner.platform,
            runner.docker_image.removeprefix('docker.io/'),
            runner.service_version,
        )
        for runner in matches
    }
    if len(identities) > 1:
        raise PDRoleConflict(
            'multiple_artifacts',
            f"Role '{role.name}' matches several Runner images; narrow Worker placement.",
            role.name,
        )
    return matches[0] if matches else None


def _runner_for_version(
    runners: List[Runner], version: str, role: RoleSpec
) -> Optional[Runner]:
    matches = [runner for runner in runners if runner.service_version == version]
    return _unambiguous_runner(matches, role)


def _runner_for_image(
    runners: List[Runner], image: str, role: RoleSpec
) -> Optional[Runner]:
    reference = image.removeprefix('docker.io/')
    matches = [
        runner
        for runner in runners
        if runner.docker_image.removeprefix('docker.io/') == reference
    ]
    return _unambiguous_runner(matches, role)


def _select_version(
    role: RoleSpec,
    backend: Optional[InferenceBackend],
    requested: Optional[str],
    runners: List[Runner],
    version_range: Optional[str],
) -> Tuple[Optional[str], VersionConfig]:
    configs = backend.version_configs.root if backend else {}
    runner_versions = list(dict.fromkeys(row.service_version for row in runners))
    if requested is not None:
        if requested not in configs and requested not in runner_versions:
            raise PDRoleConflict(
                'version_not_found',
                f"Version {requested!r} is unavailable for role '{role.name}'.",
                role.name,
                'backend_version',
                params={'version': str(requested)},
            )
        return requested, configs.get(requested, VersionConfig())

    default = backend.resolve_target_version() if backend else None
    names = list(
        dict.fromkeys(([default] if default else []) + runner_versions + list(configs))
    )
    matching = [
        name
        for name in names
        if not version_range or version_in_range(name, version_range) is not False
    ]
    selected = next(iter(matching or names), None)
    return selected, configs.get(selected, VersionConfig())


def _defaults(
    backend: Optional[InferenceBackend], fallback: List[str]
) -> Tuple[List[str], str]:
    if backend and backend.default_backend_param is not None:
        return backend.default_backend_param, 'backend_default'
    return fallback, 'recipe'


def _command(
    role_command: Optional[str],
    config: VersionConfig,
    backend: Optional[InferenceBackend],
    recipe_run_command: Optional[str] = None,
    recipe_entrypoint: Optional[List[str]] = None,
) -> Tuple[Optional[str], str, Optional[List[str]]]:
    if role_command and role_command.strip():
        return role_command, 'role', None
    entrypoint = config.entrypoint or (backend.default_entrypoint if backend else None)
    args = shlex.split(entrypoint) if entrypoint else None
    if config.run_command and config.run_command.strip():
        return config.run_command, 'backend_version', args
    if recipe_run_command and recipe_run_command.strip():
        return recipe_run_command, 'recipe', recipe_entrypoint
    if backend and backend.default_run_command and backend.default_run_command.strip():
        return backend.default_run_command, 'backend_default', args
    return None, 'image_entrypoint', args


def _named_ports(
    role: RoleSpec, recipe: List[PDPortSpec], *declarations: Optional[List[PDPortSpec]]
) -> List[PDPortSpec]:
    ports = {port.name: port for port in recipe}
    for port in (port for declaration in declarations for port in declaration or []):
        declared = ports.get(port.name)
        if declared and declared != port:
            # The version can repeat a named port declaration without specifying
            # which channel the recipe uses to pass it to the program.
            if declared.count == port.count and declared.scope == port.scope:
                continue
            raise PDRoleConflict(
                'port_conflict',
                f'Named port {port.name!r} conflicts with another declaration.',
                role.name,
                port.name,
                params={'port': str(port.name)},
            )
        if port.scope != PDPortScopeEnum.INSTANCE:
            raise PDRoleConflict(
                'unsupported_port_scope',
                f'Named port {port.name!r} needs instance scope.',
                role.name,
                port.name,
                params={'port': str(port.name)},
            )
        ports[port.name] = port
    return list(ports.values())


def _compose_role(
    model: ModelSpecBase,
    role: RoleSpec,
    backend: Optional[InferenceBackend],
    config: VersionConfig,
    resolved: PDResolvedRole,
    required: Dict[str, str],
    fallback: List[str],
) -> PDResolvedRole:
    defaults, source = _defaults(backend, fallback)
    resolved.backend_parameters, resolved.parameter_sources = resolve_parameters(
        role,
        model,
        defaults=defaults,
        default_source=source,
        required=required,
    )
    resolved.env, resolved.env_sources = resolve_environment(
        role,
        model,
        backend=(backend.default_env or {}) if backend else {},
        version=config.env or {},
        required=resolved.required_env,
    )
    resolved.health_check_path = (
        backend.health_check_path if backend else None
    ) or resolved.health_check_path
    if backend and backend.common_parameters:
        resolved.common_parameters = list(backend.common_parameters)
    return resolved


def _validate_nixl_connector_override(
    role: str, parameters: List[str], connector: Dict
) -> None:
    overrides = [
        tokens
        for flag, tokens in argument_groups(parameters, tokenized=True)
        if flag == '--kv-transfer-config'
    ]
    if not overrides:
        return
    if len(overrides) == 1:
        flag, *values = overrides[0]
        _, sep, inline_value = flag.partition('=')
        raw = [inline_value, *values] if sep else values
        if len(raw) == 1:
            try:
                descriptor = json.loads(raw[0])
            except ValueError:
                descriptor = None
            if isinstance(descriptor, dict):
                for key in ('kv_connector', 'kv_role'):
                    if descriptor.get(key) != connector.get(key):
                        raise PDRoleConflict(
                            'invalid_connector_override',
                            f"Keep {key}={connector[key]!r} for this transport and role.",
                            role,
                            '--kv-transfer-config',
                            params={'key': str(key), 'value': str(connector[key])},
                        )
                return
    raise PDRoleConflict(
        'invalid_connector_override',
        'Set exactly one --kv-transfer-config JSON object for this role.',
        role,
        '--kv-transfer-config',
        params={'variant': 'single_json'},
    )


def _combined_version_range(
    recipe: PDRecipe,
    role_name: str,
    features: Optional[List[str]] = None,
    *,
    fallback: Optional[str] = None,
) -> Optional[str]:
    parts: List[str] = []
    base = recipe.requires.get(role_name) or fallback
    if base:
        parts.append(base)
    for name in features or ():
        feature = recipe.features.get(name)
        if feature and (constraint := feature.requires.versions.get(role_name)):
            parts.append(constraint)
    return ','.join(parts) if parts else None


def resolve_engine_role(
    model: ModelSpecBase,
    role: RoleSpec,
    recipe: PDRecipe,
    backend: Optional[InferenceBackend],
    runner_catalog: Dict[str, List[Runner]],
    *,
    features: Optional[List[str]] = None,
    issues: Optional[List[PDResolutionReason]] = None,
) -> Tuple[PDResolvedRole, bool]:
    name = get_backend(model, role)
    family = backend_family_from_definition(name, backend)
    runners = runner_catalog.get(role.name, runner_catalog.get(name, []))
    requested = role_backend_field(role, 'backend_version', model.backend_version)
    role_image = role_backend_field(role, 'image_name', model.image_name)
    if role_image and requested:
        raise PDRoleConflict(
            'image_and_version',
            f"Role '{role.name}' cannot set an image and pin a version.",
            role.name,
        )
    version_range = _combined_version_range(
        recipe, role.name, features, fallback=recipe.mode_spec.backend_versions
    )
    image_runner = _runner_for_image(runners, role_image, role) if role_image else None
    selected, config = _select_version(
        role,
        backend,
        image_runner.service_version if image_runner else requested,
        runners,
        # A vendor version identifies an image configuration and can be arbitrary.
        version_range if family == name else None,
    )
    image = role_image or config.image_name
    if image_runner:
        artifact = _artifact(image_runner).model_copy(update={'image_name': role_image})
    elif image:
        artifact = PDImageArtifact(image_name=image)
    elif selected and (runner := _runner_for_version(runners, selected, role)):
        artifact = _artifact(runner)
    else:
        artifact = None
    settings = recipe.mode_spec.role(role.name)
    command, source, entrypoint = _command(
        role_backend_field(role, 'run_command', model.run_command),
        config,
        backend,
        recipe_run_command=settings.run_command if settings else None,
        recipe_entrypoint=settings.entrypoint if settings else None,
    )
    args = settings.args if settings else []
    required = {flag: 'recipe' for flag, _ in argument_groups(args) if flag}
    if settings and settings.connector:
        required['--kv-transfer-config'] = 'recipe'
    resolved = PDResolvedRole(
        backend=name,
        backend_family=family if family != name else None,
        backend_frameworks=(
            sorted(version_config_frameworks(config))
            if family != name and not role_image
            else []
        ),
        backend_version=selected,
        image_name=artifact.image_name if artifact else None,
        image_source=(
            ('role' if role.image_name else 'deployment')
            if role_image
            else 'backend_version' if image else 'runner' if artifact else None
        ),
        run_command=command,
        command_source=source,
        entrypoint=entrypoint,
        artifact=artifact,
        required_args=args,
        required_env=settings.env if settings else {},
        ports=_named_ports(role, settings.ports if settings else []),
    )
    editable_nixl = (
        recipe.mode_spec.name == 'vllm-nixl'
        and family == 'vLLM'
        and role.name in ('prefill', 'decode')
        and bool(settings and settings.connector)
    )
    resolved = _compose_role(
        model,
        role,
        backend,
        config,
        resolved,
        required,
        [],
    )
    if editable_nixl:
        _validate_nixl_connector_override(
            role.name, resolved.backend_parameters, settings.connector
        )
    if (
        role.name in ('prefill', 'decode')
        and recipe.mode_spec.router
        and recipe.mode_spec.router.sglang_kv_events
    ):
        _check_sglang_events_engine(role, resolved, issues=issues)
    return resolved, family == name and (not role_image or image_runner is not None)


def refresh_resolved_engine_role(
    model: ModelSpecBase,
    role: RoleSpec,
    recipe: PDRecipe,
    backends: Dict[str, InferenceBackend],
    resolved: PDResolvedRole,
) -> PDResolvedRole:
    """Re-derive engine role args/env/ports after conditional feature clauses update mode_spec."""
    backend = backends.get(resolved.backend)
    configs = backend.version_configs.root if backend else {}
    config = configs.get(resolved.backend_version, VersionConfig())
    settings = recipe.mode_spec.role(role.name)
    args = settings.args if settings else []
    required = {flag: 'recipe' for flag, _ in argument_groups(args) if flag}
    if settings and settings.connector:
        required['--kv-transfer-config'] = 'recipe'
    resolved.required_args = args
    resolved.required_env = settings.env if settings else {}
    resolved.ports = _named_ports(role, settings.ports if settings else [])
    resolved = _compose_role(
        model,
        role,
        backend,
        config,
        resolved,
        required,
        [],
    )
    if (
        recipe.mode_spec.name == 'vllm-nixl'
        and (resolved.backend_family or resolved.backend) == 'vLLM'
        and role.name in ('prefill', 'decode')
        and bool(settings and settings.connector)
    ):
        _validate_nixl_connector_override(
            role.name, resolved.backend_parameters, settings.connector
        )
    return resolved


def observed_router_flags(router: PDResolvedRole) -> Set[str]:
    """Return CLI flags verified for the resolved Router bundle."""
    bundle = router.bundle
    if bundle is None:
        return set()
    if bundle.cli_flags is not None:
        return set(bundle.cli_flags)
    if verified_native_router_bundle(
        router.artifact,
        bundle,
        standalone=router.image_source == 'role_catalog',
    ):
        if bundle.name == 'sgl-router':
            return set(_SGLANG_PACKAGED_ROUTER_FLAGS)
        if bundle.name == 'vllm-router':
            return set(_VLLM_PACKAGED_ROUTER_FLAGS)
    return set()


def refresh_resolved_router_role(
    model: ModelSpecBase,
    role: RoleSpec,
    recipe: PDRecipe,
    resolved: PDResolvedRole,
) -> PDResolvedRole:
    """Re-derive router args/env/ports after conditional feature clauses update mode_spec."""
    router = recipe.mode_spec.router
    ports = _named_ports(role, router.ports)
    required_args, required = _managed_router_args(
        role, router, resolved.run_command, ports
    )
    default_args = [token for item in router.tunable_args for token in item.tokens]
    resolved.ports = ports
    resolved.required_args = required_args
    resolved.required_env = router.env
    compose_role = (
        role.model_copy(update={'env_mode': 'replace'})
        if router.adapter == 'motor_v1'
        else role
    )
    resolved = _compose_role(
        model,
        compose_role,
        None,
        VersionConfig(),
        resolved,
        required,
        default_args,
    )
    if router.adapter == 'motor_v1':
        from gpustack.utils.motor_parameters import (
            parse_motor_parameters,
            validate_motor_environment,
        )

        parse_motor_parameters(resolved.backend_parameters)
        validate_motor_environment(resolved.env)
    return resolved


def _has_stock_vllm_discovery_version(prefill: PDResolvedRole) -> bool:
    return bool(
        prefill.backend == BackendEnum.VLLM
        and prefill.backend_version
        and version_in_range(
            prefill.backend_version, _VLLM_STOCK_EVENT_DISCOVERY_VERSIONS
        )
    )


def _uses_stock_vllm_router_discovery(
    recipe: PDRecipe, router_version: Optional[str]
) -> bool:
    return matches_vllm_stock_kv_router_version(
        router_version, recipe.vllm_stock_kv_router_versions
    )


def _vllm_event_router_version_filter(
    recipe: PDRecipe, prefill: PDResolvedRole
) -> Optional[Callable[[str], bool]]:
    stock = _has_stock_vllm_discovery_version(prefill)
    legacy = _has_vllm_discovery_evidence(prefill.artifact)
    if not (stock or legacy):
        # Let the Prefill compatibility check describe the missing proof.
        return None
    return lambda version: (
        stock and _uses_stock_vllm_router_discovery(recipe, version)
    ) or (legacy and version == LEGACY_NATIVE_VLLM_ROUTER_VERSION)


def finalize_vllm_event_prefill(
    recipe: PDRecipe,
    role: RoleSpec,
    prefill: PDResolvedRole,
    router: PDResolvedRole,
    *,
    version_known: bool,
    issues: Optional[List[PDResolutionReason]] = None,
) -> PDRecipe:
    """Choose the Prefill discovery protocol required by the resolved Router."""
    if not recipe.mode_spec.router.vllm_kv_events:
        return recipe

    prefill.capabilities = [
        flag for flag in prefill.capabilities if flag not in _VLLM_EVENT_ENGINE_FLAGS
    ]
    router_version = router.bundle.version if router.bundle else None
    custom_router = (
        router.image_source == 'role'
        and router.bundle is None
        and router.artifact is not None
    )
    stock = custom_router or _uses_stock_vllm_router_discovery(recipe, router_version)
    if not stock and router_version != LEGACY_NATIVE_VLLM_ROUTER_VERSION:
        reason = PDResolutionReason(
            code='feature_capability_unavailable',
            message=(
                f'Router version {router_version!r} has no supported KV Events '
                'discovery protocol.'
            ),
            role=role.name,
            setting='kv_event_routing',
            params={'variant': 'router_discovery', 'version': str(router_version)},
        )
        if issues is not None and prefill.artifact is not None:
            issues.append(reason)
            return recipe
        raise PDRoleConflict(
            reason.code,
            reason.message,
            reason.role,
            reason.setting,
            params=reason.params,
        )
    if stock:
        if (
            not version_known
            or prefill.image_source not in ('runner', 'role', 'deployment')
            or not _has_stock_vllm_discovery_version(prefill)
        ):
            router_label = router_version or router.image_name or 'custom'
            reason = PDResolutionReason(
                code='feature_capability_unavailable',
                message=(
                    f'Router {router_label} needs a known vLLM 0.31.0 or newer '
                    'Prefill image for KV Event Routing.'
                ),
                role=role.name,
                setting='kv_event_routing',
                params={'variant': 'vllm_prefill_version', 'router': str(router_label)},
            )
            if issues is not None and prefill.artifact is not None:
                issues.append(reason)
                return recipe
            raise PDRoleConflict(
                reason.code,
                reason.message,
                reason.role,
                reason.setting,
                params=reason.params,
            )
    elif not _has_vllm_discovery_evidence(prefill.artifact):
        return recipe

    if prefill.run_command or prefill.entrypoint not in (None, ['vllm', 'serve']):
        raise PDRoleConflict(
            'vllm_events_managed_command_required',
            'vLLM KV Events needs the managed Prefill command to expose cache metadata.',
            role.name,
            'run_command',
        )
    prefill.capabilities.extend(_VLLM_EVENT_ENGINE_FLAGS)
    if stock:
        return _enable_stock_vllm_discovery(recipe, role, prefill)
    prefill.entrypoint = [VLLM_KV_EVENT_WRAPPER, 'serve']
    prefill.command_source = 'recipe'
    return recipe


def _enable_stock_vllm_discovery(
    recipe: PDRecipe, role: RoleSpec, prefill: PDResolvedRole
) -> PDRecipe:
    must_have = {
        _VLLM_SCALE_OUT_FLAG: [_VLLM_SCALE_OUT_FLAG],
        _VLLM_HASH_ALGORITHM_FLAG: [_VLLM_HASH_ALGORITHM_FLAG, 'sha256_cbor'],
        '--enable-prefix-caching': ['--enable-prefix-caching'],
    }
    flags = argument_groups(prefill.backend_parameters, tokenized=True)
    if (
        {flag for flag, _ in flags}
        & {
            '--disable-log-stats',
            '--disable-scale-out',
            '--no-enable-scale-out',
            '--no-enable-prefix-caching',
        }
        or (set(must_have) | {_VLLM_EVENT_CONFIG_FLAG}) & suppressed_parameters(role)
        or any(
            _flag_values(tokens) != values[1:]
            for flag, tokens in flags
            if (values := must_have.get(flag)) is not None
        )
    ):
        raise PDRoleConflict(
            'vllm_events_engine_settings_unsupported',
            'vLLM KV Events needs Prefill scale-out, metrics and sha256_cbor caching.',
            role.name,
            'backend_parameters',
        )
    if (
        prefill.env.get(_VLLM_FULL_HASH_ENV, '0') != '0'
        or _VLLM_FULL_HASH_ENV in suppressed_environment(role)
        or 'PYTHONHASHSEED' in prefill.env
    ):
        raise PDRoleConflict(
            'vllm_events_engine_settings_unsupported',
            'vLLM KV Events needs full SHA-256 event hashes and the default hash seed.',
            role.name,
            'env',
        )
    mode = recipe.mode_spec.model_copy(deep=True)
    settings = mode.role(role.name)
    replay = next(port for port in settings.ports if port.name == 'kv_events')
    replay = replay.model_copy(update={'name': _VLLM_EVENT_REPLAY_PORT})
    prefill.ports = _named_ports(role, [*settings.ports, replay], prefill.ports)
    settings.ports = prefill.ports

    groups = dict(argument_groups(prefill.required_args, tokenized=True))
    descriptor = json.loads(groups[_VLLM_EVENT_CONFIG_FLAG][1])
    descriptor.update(
        topic='{{kv_event_topic}}',
        replay_endpoint='tcp://*:{{ports.kv_events_replay}}',
    )
    override = _vllm_event_publisher_override(role, flags, descriptor)
    if override is not None:
        descriptor = override
        prefill.backend_parameters = [
            token
            for flag, tokens in flags
            if flag != _VLLM_EVENT_CONFIG_FLAG
            for token in tokens
        ]
    groups[_VLLM_EVENT_CONFIG_FLAG] = [
        _VLLM_EVENT_CONFIG_FLAG,
        json.dumps(descriptor, separators=(',', ':')),
    ]
    groups.update(must_have)
    args = [argument for tokens in groups.values() for argument in tokens]
    settings.args = args
    prefill.required_args = args
    settings.env[_VLLM_FULL_HASH_ENV] = '0'
    prefill.required_env = settings.env
    prefill.env_sources.setdefault(_VLLM_FULL_HASH_ENV, 'recipe')
    for flag in must_have:
        prefill.parameter_sources.setdefault(flag, 'recipe')
    return recipe.model_copy(update={'mode_spec': mode})


def _vllm_event_publisher_override(
    role: RoleSpec, flags: List[Tuple[str, List[str]]], expected: Dict
) -> Optional[Dict]:
    overrides = [
        _flag_values(tokens)
        for flag, tokens in flags
        if flag == _VLLM_EVENT_CONFIG_FLAG
    ]
    if not overrides:
        return None
    if len(overrides) == 1 and len(overrides[0]) == 1:
        try:
            descriptor = json.loads(overrides[0][0])
        except ValueError:
            descriptor = None
        if isinstance(descriptor, dict) and all(
            descriptor.get(name) == value for name, value in expected.items()
        ):
            return descriptor
    raise PDRoleConflict(
        'vllm_events_engine_settings_unsupported',
        'Keep the KV publisher, live endpoint, replay endpoint and topic from the recipe.',
        role.name,
        _VLLM_EVENT_CONFIG_FLAG,
    )


def _check_sglang_dp_aware(
    role: RoleSpec, router: PDResolvedRole, router_flags: Set[str]
) -> None:
    # A failed bundle match can also leave router.bundle unset. Only an
    # unprobed custom image can proceed through the usual confirmation flow.
    unprobed_custom_image = (
        router.image_source == 'role'
        and router.bundle is None
        and router.artifact is not None
        and not _has_pack_bundle_probe(router.artifact)
    )
    if not unprobed_custom_image and '--dp-aware' not in router_flags:
        raise PDRoleConflict(
            'feature_capability_unavailable',
            'Multi-rank SGLang Prefill requires a Router image that supports '
            '--dp-aware. Choose a compatible image or disable KV Event Routing.',
            'router',
            '--dp-aware',
            params={'feature': 'kv_event_routing', 'capabilities': '--dp-aware'},
        )

    # The Worker replaces matching command flags with the role's overrides.
    overridden = '--dp-aware' in overridden_parameters(role)
    argv = (
        router.backend_parameters
        if overridden
        else safe_split(router.run_command or '')
    )
    options = [
        tokens
        for flag, tokens in argument_groups(argv, tokenized=True)
        if flag == '--dp-aware'
    ]
    if overridden and not options:
        raise PDRoleConflict(
            'invalid_configuration',
            'Multi-rank SGLang Prefill requires --dp-aware. Remove its suppression '
            'on the Router or disable KV Event Routing.',
            'router',
            '--dp-aware',
        )
    if options and options != [['--dp-aware']]:
        raise PDRoleConflict(
            'invalid_configuration',
            'Pass --dp-aware once without a value or let GPUStack add it automatically.',
            'router',
            '--dp-aware',
        )


def configure_sglang_event_routing(
    mode: PDMode,
    prefill: PDResolvedRole,
    router_role: RoleSpec,
    resolved_router: PDResolvedRole,
    router_flags: Set[str],
) -> bool:
    """Size the publisher band and enable rank selection on this recipe copy."""
    router = mode.router
    if not router or not router.sglang_kv_events:
        return False
    ranks, _ = sglang_kv_event_parallelism(
        prefill.entrypoint, prefill.run_command, prefill.env, prefill.backend_parameters
    )
    if ranks == 1:
        return False
    _check_sglang_dp_aware(router_role, resolved_router, router_flags)
    # Each rank binds base + rank. The Engine and Router still need only
    # one base address per Prefill instance.
    settings = mode.role('prefill')
    for port in settings.ports:
        if port.name == 'kv_events':
            port.count = ranks
    prefill.ports = settings.ports
    router.connection_args.append('--dp-aware')
    # Persist the same command that the Worker will render from these parts.
    router.command = []
    router.compose_command()
    return True


def _check_sglang_events_engine(
    role: RoleSpec,
    resolved: PDResolvedRole,
    *,
    issues: Optional[List[PDResolutionReason]] = None,
) -> None:
    incompatible = {
        '--disable-radix-cache',
        '--skip-tokenizer-init',
        '--tokenizer',
        '--tokenizer-path',
        '--tokenizer-revision',
    } & {
        flag for flag, _ in argument_groups(resolved.backend_parameters, tokenized=True)
    }
    if incompatible:
        raise PDRoleConflict(
            'sglang_events_tokenizer_mismatch',
            'SGLang KV Events requires the deployment tokenizer and radix cache.',
            role.name,
            sorted(incompatible)[0],
        )
    artifact = resolved.artifact
    if artifact is None:
        raise PDRoleConflict(
            'sglang_events_engine_unverified',
            'SGLang KV Events requires an official SGLang Runner image.',
            role.name,
        )
    if resolved.image_source != 'runner':
        reason = PDResolutionReason(
            code='sglang_events_engine_unverified',
            message=(
                'SGLang KV Events is only verified with official SGLang Runner '
                'images. Please review the configuration.'
            ),
            role=role.name,
        )
        if issues is not None:
            issues.append(reason)
        else:
            raise PDRoleConflict(
                reason.code,
                reason.message,
                reason.role,
                reason.setting,
                params=reason.params,
            )
    if role.name == 'prefill':
        resolved.capabilities = list(
            dict.fromkeys([*resolved.capabilities, 'kv_events', 'kv_event_discovery'])
        )


def _artifact_bundle_version(router: str, engine: PDResolvedRole) -> Optional[str]:
    if engine.artifact and engine.artifact.dependencies:
        return engine.artifact.dependencies.get(_ROUTER_DEPENDENCIES.get(router))
    return None


def _observed_router_bundle(
    role: RoleSpec,
    name: str,
    artifact: Optional[PDImageArtifact],
    entrypoint: List[str],
    required_flags: List[str],
    desired_version: Optional[str],
    *,
    role_catalog_image: bool = False,
    issues: Optional[List[PDResolutionReason]] = None,
) -> Optional[PDBundleArtifact]:
    key = _ROUTER_DEPENDENCIES.get(name)
    if not artifact or artifact.bundles is None or not key or not entrypoint:
        return None
    executable, *prefix = entrypoint
    candidates = [bundle for bundle in artifact.bundles if bundle.name == key]
    if not candidates:
        return None
    matches = [
        bundle
        for bundle in candidates
        if _entrypoint_matches(executable, bundle)
        and prefix == bundle.args
        and (
            not _is_compact_native_bundle(bundle)
            or verified_native_router_bundle(
                artifact, bundle, standalone=role_catalog_image
            )
        )
        and (bundle.cli_flags is None or set(required_flags) <= set(bundle.cli_flags))
    ]
    if desired_version is not None:
        matches = [bundle for bundle in matches if bundle.version == desired_version]
    if len(matches) != 1:
        qualifier = 'several' if matches else 'no'
        reason = PDResolutionReason(
            code='router_entrypoint_unverified',
            message=(
                f'The image records {qualifier} matching Router entrypoints '
                'and CLI capabilities.'
            ),
            role=role.name,
            params={'qualifier': str(qualifier)},
        )
        if issues is not None:
            issues.append(reason)
            return None
        raise PDRoleConflict(
            reason.code,
            reason.message,
            reason.role,
            reason.setting,
            params=reason.params,
        )
    return matches[0]


def _packaged_native_router(
    name: str,
    artifact: Optional[PDImageArtifact],
    entrypoint: List[str],
    desired_version: Optional[str],
) -> Optional[PDBundleArtifact]:
    """Resolve the pinned executables checked by the standard Runner build."""
    if not artifact or len(entrypoint) != 1 or _has_pack_bundle_probe(artifact):
        return None
    executable = entrypoint[0]
    if name == 'vLLM Router' and executable == _VLLM_NATIVE_ROUTER_ENTRYPOINT:
        package = _VLLM_NATIVE_ROUTER_PACKAGE
        version = artifact.dependencies.get(package)
        if version not in _VLLM_NATIVE_ROUTER_VERSIONS:
            return None
        flags = _VLLM_PACKAGED_ROUTER_FLAGS
    elif name == 'sgl-router' and PurePosixPath(executable).name == 'sgl-router':
        package = 'sgl-router'
        version = _SGLANG_NATIVE_ROUTER_VERSION
        flags = _SGLANG_PACKAGED_ROUTER_FLAGS
    else:
        return None
    if artifact.dependencies.get(package) != version or desired_version not in (
        None,
        version,
    ):
        return None
    return PDBundleArtifact(
        name=_ROUTER_DEPENDENCIES[name],
        version=version,
        entrypoint=executable,
        launch_mode='native_binary',
        cli_flags=sorted(flags),
    )


def _native_vllm_bundle(bundle: PDBundleArtifact) -> bool:
    return (
        bundle.name == _ROUTER_DEPENDENCIES['vLLM Router']
        and bundle.launch_mode == 'native_binary'
        and bundle.entrypoint == _VLLM_NATIVE_ROUTER_ENTRYPOINT
        and not bundle.args
        and _VLLM_PACKAGED_ROUTER_FLAGS <= set(bundle.cli_flags or [])
    )


def _has_pack_bundle_probe(artifact: PDImageArtifact) -> bool:
    """An explicit Pack observation takes precedence over dependency-only data."""
    return artifact.bundles is not None


def _is_compact_native_bundle(bundle: PDBundleArtifact) -> bool:
    return (
        bundle.name in _NATIVE_PACK_ROUTER_DEPENDENCIES
        and bundle.launch_mode is None
        and bundle.cli_flags is None
    )


def verified_native_router_bundle(
    artifact: Optional[PDImageArtifact],
    bundle: Optional[PDBundleArtifact],
    *,
    standalone: bool = False,
) -> bool:
    """Check a compact native launcher against its source's image evidence."""
    if not (
        artifact
        and bundle
        and _is_compact_native_bundle(bundle)
        and bundle in (artifact.bundles or [])
        and _PACK_PLATFORM.fullmatch(artifact.platform or '')
        and not bundle.args
    ):
        return False
    if standalone:
        return bundle.entrypoint == f'/usr/local/bin/{bundle.name}'
    if (
        artifact.dependencies.get(_NATIVE_PACK_ROUTER_DEPENDENCIES[bundle.name])
        != bundle.version
    ):
        return False
    if bundle.name == 'vllm-router':
        return bundle.entrypoint == _VLLM_NATIVE_ROUTER_ENTRYPOINT
    executable = PurePosixPath(bundle.entrypoint)
    return (
        executable.is_absolute()
        and executable.name == 'sgl-router'
        and '\x00' not in bundle.entrypoint
    )


def _native_vllm_runner_version(artifact: Optional[PDImageArtifact]) -> Optional[str]:
    if not artifact:
        return None
    version = artifact.dependencies.get(_VLLM_NATIVE_ROUTER_PACKAGE)
    if any(
        bundle.name == 'vllm-router'
        and bundle.version == version
        and (
            _native_vllm_bundle(bundle)
            or verified_native_router_bundle(artifact, bundle)
        )
        for bundle in artifact.bundles or []
    ):
        return version
    if not _has_pack_bundle_probe(artifact) and version in _VLLM_NATIVE_ROUTER_VERSIONS:
        return version
    return None


def _entrypoint_matches(executable: str, bundle: PDBundleArtifact) -> bool:
    if '/' in executable:
        return executable == bundle.entrypoint
    name = PurePosixPath(bundle.entrypoint).name
    return executable == name or (
        executable in ('python', 'python3')
        and bundle.launch_mode == 'python_module'
        and name.startswith('python')
    )


def _flag_values(tokens: List[str]) -> List[str]:
    _, separator, value = tokens[0].partition('=')
    return ([value] if separator else []) + tokens[1:]


def _managed_router_args(
    role: RoleSpec, router: PDRouter, command: Optional[str], ports: List[PDPortSpec]
):
    required = dict.fromkeys(router.platform_owned_flags, 'platform')
    groups = dict(argument_groups(router.connection_args))
    required.update(dict.fromkeys(groups, 'recipe'))
    authored = (
        dict(argument_groups(safe_split(command), tokenized=True)) if command else {}
    )
    for flag in authored.keys() & required.keys():
        if flag not in groups or _flag_values(authored[flag]) != _flag_values(
            groups[flag]
        ):
            raise PDRoleConflict(
                'router_command_conflict',
                f'Router base command conflicts with {flag!r}.',
                role.name,
                flag,
                params={'flag': str(flag)},
            )
        required[flag] = 'backend_command'
    named = {port.name for port in ports}
    for name in re.findall(r'\{\{\s*ports\.([A-Za-z_]\w*)\s*\}\}', command or ''):
        if name not in named:
            raise PDRoleConflict(
                'unknown_port',
                f'Router command references undeclared port {name!r}.',
                role.name,
                name,
                params={'port': str(name)},
            )
    return (
        [
            token
            for flag, tokens in groups.items()
            if flag not in authored
            for token in tokens
        ],
        required,
    )


def _recipe_router_image(router: PDRouter) -> Optional[str]:
    image = router.image
    return image if image and "{{" not in image else None


def _router_image_artifact(
    image: Optional[str], engine: PDResolvedRole, worker_platform: Optional[str]
) -> Optional[PDImageArtifact]:
    artifact = engine.artifact
    if not image:
        return artifact
    if artifact and artifact.image_name.removeprefix(
        'docker.io/'
    ) == image.removeprefix('docker.io/'):
        return artifact.model_copy(update={'image_name': image})
    return _standalone_router_artifact(
        image, worker_platform or (artifact.platform if artifact else None)
    )


def _select_catalog_router_image(
    catalog: RoleImageCatalog,
    role: RoleSpec,
    router_name: str,
    recipe: PDRecipe,
    version: Optional[str],
    bundled_version: Optional[str],
    platforms: Optional[Set[str]],
    motor_engines: Optional[List[EngineCoordinate]],
    *,
    features: Optional[List[str]] = None,
    require_image: bool,
    allow_bundle_fallback: bool,
    preferred_platform: Optional[str],
    version_matches: Optional[Callable[[str], bool]],
) -> Optional[RoleImageSelection]:
    if (
        router_name == 'SGLang Model Gateway'
        and bundled_version
        and version in (None, bundled_version)
    ):
        return None
    try:
        selection = catalog.select(
            router_name,
            version=version,
            version_range=_combined_version_range(recipe, 'router', features),
            version_matches=version_matches,
            platforms=platforms,
            engines=motor_engines,
            preferred_platform=preferred_platform,
        )
        if selection is None and require_image and not allow_bundle_fallback:
            raise NoCompatibleRoleImage(
                f'No published standalone image for {router_name}.'
            )
    except ValueError as exc:
        if allow_bundle_fallback and isinstance(exc, NoCompatibleRoleImage):
            return None
        if isinstance(exc, NoCompatibleRoleImage) and 'standalone' in str(exc):
            variant = 'no_standalone'
        elif isinstance(exc, NoCompatibleRoleImage):
            # None leaves placement open. An empty set rules out every image
            # because no eligible Router Worker supplied a supported platform.
            if platforms is not None and not platforms:
                raise PDRoleConflict(
                    'worker_unconfirmed',
                    'No ready Worker in this placement can run the Router. '
                    'Check the Worker selector, Worker and Server versions, '
                    'PD execution schema support and CPU architecture.',
                    role.name,
                ) from exc
            variant = 'no_compatible'
        else:
            variant = 'multiple'
        raise PDRoleConflict(
            'router_catalog_image_unavailable',
            str(exc),
            role.name,
            'backend_version',
            params={'variant': variant, 'router': router_name},
        ) from exc
    return selection


class _RouterImage(NamedTuple):
    artifact: Optional[PDImageArtifact]
    source: Optional[str]
    explicit: bool
    entrypoint: Optional[List[str]]
    health_path: Optional[str]
    capabilities: Optional[List[str]]


def _resolve_router_image(
    role: RoleSpec,
    recipe: PDRecipe,
    router_name: str,
    engine: PDResolvedRole,
    version: Optional[str],
    *,
    features: Optional[List[str]] = None,
    worker_platform: Optional[str],
    role_catalog: RoleImageCatalog,
    cpu_platforms: Optional[Set[str]],
    motor_engines: Optional[List[EngineCoordinate]],
) -> _RouterImage:
    router = recipe.mode_spec.router
    recipe_image = _recipe_router_image(router)
    native_vllm_recipe = bool(
        router_name == 'vLLM Router'
        and recipe_image
        and native_vllm_router_image_version(recipe_image)
    )
    require_image = router_name == 'MindIE-Motor' or (
        router_name == 'vLLM Router' and (native_vllm_recipe or router.vllm_kv_events)
    )
    native_router = router_name in ('vLLM Router', 'sgl-router')
    engine_platform = engine.artifact.platform if engine.artifact else None
    preferred_platform = worker_platform or engine_platform
    if cpu_platforms is None and preferred_platform:
        cpu_platforms = {preferred_platform}
    can_place_bundle = (
        not engine_platform or cpu_platforms is None or engine_platform in cpu_platforms
    )
    packaged_version = _native_vllm_runner_version(engine.artifact)
    use_packaged_native = bool(
        router_name == 'vLLM Router'
        and (recipe_image is None or native_vllm_recipe)
        and not role.image_name
        and packaged_version is not None
        and version in (None, packaged_version)
        and can_place_bundle
    )
    catalog_selection = None
    bundled_version = (
        packaged_version
        if use_packaged_native
        else _artifact_bundle_version(router_name, engine)
    )
    if router_name != 'Custom' and not role.image_name:
        version_matches = (
            _vllm_event_router_version_filter(recipe, engine)
            if router.vllm_kv_events and version is None
            else None
        )
        allow_bundle_fallback = bool(
            native_router
            and bundled_version
            and version in (None, bundled_version)
            and can_place_bundle
            and (version_matches is None or version_matches(bundled_version))
        )
        catalog_selection = _select_catalog_router_image(
            role_catalog,
            role,
            router_name,
            recipe,
            version,
            bundled_version,
            cpu_platforms,
            motor_engines,
            features=features,
            require_image=require_image,
            allow_bundle_fallback=allow_bundle_fallback,
            preferred_platform=preferred_platform if native_router else None,
            version_matches=version_matches,
        )
    image = (
        role.image_name
        or (catalog_selection.image.image if catalog_selection else None)
        or (None if use_packaged_native or require_image else recipe_image)
    )
    if image and role.image_name and role.backend_version:
        raise PDRoleConflict(
            'image_and_version',
            'Router cannot set an image and pin a version.',
            role.name,
        )
    artifact = (
        catalog_selection.artifact()
        if catalog_selection
        else _router_image_artifact(image, engine, worker_platform)
    )
    if native_router and not image and artifact is not None and not can_place_bundle:
        raise PDRoleConflict(
            'router_image_platform_mismatch',
            'The engine bundle has no compatible Router Worker platform.',
            role.name,
            'image_name',
            params={'variant': 'bundle_platform'},
        )
    image_source = (
        "role"
        if role.image_name
        else (
            "role_catalog"
            if catalog_selection
            else ("recipe" if image else "engine" if artifact else None)
        )
    )
    entrypoint = [_VLLM_NATIVE_ROUTER_ENTRYPOINT] if use_packaged_native else None
    if catalog_selection:
        entrypoint = catalog_selection.program.entrypoint
    program = catalog_selection.program if catalog_selection else None
    return _RouterImage(
        artifact,
        image_source,
        bool(image),
        entrypoint,
        program.health_path if program else None,
        program.capabilities if program else None,
    )


def resolve_router_role(  # noqa: C901
    model: ModelSpecBase,
    role: RoleSpec,
    recipe: PDRecipe,
    router_name: str,
    engine: PDResolvedRole,
    *,
    features: Optional[List[str]] = None,
    issues: List[PDResolutionReason],
    role_catalog: RoleImageCatalog,
    worker_platform: Optional[str] = None,
    cpu_platforms: Optional[Set[str]] = None,
    motor_engines: Optional[List[EngineCoordinate]] = None,
) -> Tuple[PDResolvedRole, Optional[str]]:
    router = recipe.mode_spec.router
    managed = router_name != 'Custom'
    if (
        role.backend
        and role.backend not in (router_name, 'Custom')
        and not (not managed and role.backend == 'MindIE-Motor')
    ):
        raise PDRoleConflict(
            'router_incompatible',
            f'Selected Router is not compatible with {router_name}.',
            role.name,
            params={'router': str(router_name)},
        )
    image = _resolve_router_image(
        role,
        recipe,
        router_name,
        engine,
        role.backend_version,
        features=features,
        worker_platform=worker_platform,
        role_catalog=role_catalog,
        cpu_platforms=cpu_platforms,
        motor_engines=motor_engines,
    )
    artifact = image.artifact
    command, source, entrypoint = _command(role.run_command, VersionConfig(), None)
    entrypoint = image.entrypoint or entrypoint
    role_custom_image = image.source == 'role'
    role_command_tokens: Optional[List[str]] = None
    if role.run_command and role.run_command.strip():
        try:
            role_command_tokens = safe_split(role.run_command)
        except ValueError as exc:
            raise PDRoleConflict(
                'router_command_invalid',
                str(exc),
                role.name,
                'run_command',
                params={'variant': 'parse_error', 'detail': str(exc)},
            ) from exc
        if not role_command_tokens:
            role_command_tokens = None
    if router.adapter == "motor_v1" and command:
        if role_custom_image and source == 'role' and role_command_tokens:
            if role_command_tokens[0].startswith('-'):
                raise PDRoleConflict(
                    'router_command_invalid',
                    'Motor Router run_command must begin with an executable.',
                    role.name,
                    'run_command',
                    params={'variant': 'motor_executable'},
                )
            entrypoint = role_command_tokens
        else:
            raise PDRoleConflict(
                "motor_command_managed",
                "Motor Coordinator uses a managed configuration and command.",
                role.name,
                "run_command",
            )
    if managed and role.run_command and not role_custom_image:
        raise PDRoleConflict(
            'managed_router_command_override',
            'A full Router command requires custom transport.',
            role.name,
            'run_command',
        )
    if not managed and role.backend == 'MindIE-Motor':
        if not image.explicit:
            raise PDRoleConflict(
                'router_image_required',
                'MindIE-Motor Router in custom transport requires an image_name.',
                role.name,
                'image_name',
            )
        if not (command or entrypoint):
            entrypoint = list(MOTOR_ENTRYPOINT)
            source = 'recipe'
    role_replaces_executable = bool(
        managed
        and role_custom_image
        and source == 'role'
        and role_command_tokens
        and not role_command_tokens[0].startswith('-')
    )
    if role_replaces_executable:
        bundle, bundled = None, None
    else:
        bundle, bundled = _resolve_router_bundle(
            role,
            router_name,
            engine,
            router,
            artifact,
            entrypoint,
            issues,
            image_override=image.explicit,
            role_image_override=role_custom_image,
            role_catalog_image=image.source == 'role_catalog',
        )
    if router.adapter == "motor_v1" and bundle is None:
        if artifact is None:
            raise PDRoleConflict(
                "motor_artifact_unverified",
                "Motor requires the verified ARM64 Coordinator artifact.",
                role.name,
                "image_name",
            )
        if not role_custom_image:
            issues.append(
                PDResolutionReason(
                    code="motor_artifact_unverified",
                    message="Motor requires the verified ARM64 Coordinator artifact.",
                    role=role.name,
                    setting="image_name",
                )
            )
    recipe_entrypoint = list(router.entrypoint) if router.entrypoint else None
    if not managed and not (command or entrypoint or recipe_entrypoint):
        raise PDRoleConflict(
            'router_command_required',
            'Custom transport needs a Router command.',
            role.name,
            'run_command',
        )
    ports = _named_ports(role, router.ports)
    required_args, required = _managed_router_args(role, router, command, ports)
    default_args = [token for item in router.tunable_args for token in item.tokens]
    definition_name = router_name if managed else (role.backend or router_name)
    common_parameters = (
        ['--log-level', '--kv-affinity-hit-rate-threshold']
        if is_built_in_pd_router(definition_name)
        and definition_name.casefold() == 'mindie-motor'
        else []
    )
    resolved = PDResolvedRole(
        backend=role.backend or router_name,
        backend_version=bundled,
        image_name=artifact.image_name if artifact else None,
        image_source=image.source,
        run_command=command,
        command_source=(
            'recipe'
            if (managed or recipe_entrypoint) and not (command or entrypoint)
            else source
        ),
        entrypoint=(
            [bundle.entrypoint, *bundle.args]
            if bundle
            else (
                None
                if role_replaces_executable and router.adapter != "motor_v1"
                else entrypoint or (recipe_entrypoint if not command else None)
            )
        ),
        artifact=artifact,
        bundle=bundle,
        health_check_path=image.health_path or router.health_path,
        ports=ports,
        required_args=required_args,
        required_env=router.env,
        peer_defaults=router_peer_defaults(router),
        common_parameters=common_parameters,
    )
    if router.adapter == "motor_v1":
        role = role.model_copy(update={"env_mode": "replace"})
    resolved = _compose_role(
        model,
        role,
        None,
        VersionConfig(),
        resolved,
        required,
        default_args,
    )
    if router.adapter == "motor_v1":
        from gpustack.utils.motor_parameters import (
            parse_motor_parameters,
            validate_motor_environment,
        )

        parse_motor_parameters(resolved.backend_parameters)
        validate_motor_environment(resolved.env)
        if image.capabilities is None:
            resolved.capabilities = list(
                dict.fromkeys([*resolved.capabilities, "conductor_query"])
            )
    if image.capabilities is not None:
        resolved.capabilities = list(
            dict.fromkeys(
                [
                    *resolved.capabilities,
                    *image.capabilities,
                ]
            )
        )
    elif (
        router_name == 'vLLM Router'
        and (
            _router_supports_vllm_kv_events(
                recipe,
                artifact,
                bundle,
                role_catalog_image=image.source == 'role_catalog',
            )
            or (
                router.vllm_kv_events
                and role_custom_image
                and bundle is None
                and artifact is not None
            )
        )
    ) or (
        router_name == 'sgl-router'
        and (
            _router_supports_sglang_kv_events(
                router,
                artifact,
                bundle,
                role_catalog_image=image.source == 'role_catalog',
            )
            or (
                router.sglang_kv_events
                and role_custom_image
                and bundle is None
                and artifact is not None
            )
        )
    ):
        resolved.capabilities = list(
            dict.fromkeys([*resolved.capabilities, 'kv_event_routing'])
        )
    if is_router_command_template(command):
        validate_router_command_template(
            command, env={**resolved.env, **resolved.required_env}
        )
    return resolved, bundled


def _vllm_event_router_flags(router: PDRouter) -> frozenset[str]:
    if '--epd-config' in router.platform_owned_flags:
        return _VLLM_EPD_EVENT_ROUTER_FLAGS
    return _VLLM_EVENT_ROUTER_FLAGS


def _router_supports_vllm_kv_events(
    recipe: PDRecipe,
    artifact: Optional[PDImageArtifact],
    bundle: Optional[PDBundleArtifact],
    *,
    role_catalog_image: bool,
) -> bool:
    if bundle is None or bundle.name != _ROUTER_DEPENDENCIES['vLLM Router']:
        return False
    supported_version = (
        _uses_stock_vllm_router_discovery(recipe, bundle.version)
        or bundle.version == LEGACY_NATIVE_VLLM_ROUTER_VERSION
    )
    if not supported_version:
        return False
    if verified_native_router_bundle(artifact, bundle, standalone=role_catalog_image):
        return True
    return bundle.launch_mode == 'native_binary' and _vllm_event_router_flags(
        recipe.mode_spec.router
    ) <= set(bundle.cli_flags or [])


def _router_supports_sglang_kv_events(
    router: PDRouter,
    artifact: Optional[PDImageArtifact],
    bundle: Optional[PDBundleArtifact],
    *,
    role_catalog_image: bool,
) -> bool:
    if bundle is None or bundle.name != _ROUTER_DEPENDENCIES['sgl-router']:
        return False
    if verified_native_router_bundle(artifact, bundle, standalone=role_catalog_image):
        return True
    required = _SGLANG_KV_EVENT_ROUTER_FLAGS | {
        flag for flag, _ in argument_groups(router.connection_args) if flag
    }
    return bundle.launch_mode == 'native_binary' and required <= set(
        bundle.cli_flags or []
    )


def _resolve_router_bundle(  # noqa: C901
    role,
    name,
    engine,
    router,
    artifact,
    entrypoint,
    issues,
    *,
    image_override: bool,
    role_image_override: bool = False,
    role_catalog_image: bool,
):
    peer_flags = [arg.flag for arg in router.peers.json_args] if router.peers else []
    required_flags = [*router.membership_api.requires_args, *peer_flags]
    if router.vllm_kv_events:
        required_flags = sorted(set(required_flags) | _vllm_event_router_flags(router))
    if name == 'sgl-router':
        required_flags = sorted(
            _SGLANG_NATIVE_ROUTER_FLAGS
            | {flag for flag, _ in argument_groups(router.connection_args) if flag}
        )
    desired = role.backend_version
    launch = entrypoint or router.entrypoint
    packaged = _packaged_native_router(name, artifact, launch, desired)
    bundle = (
        _observed_router_bundle(
            role,
            name,
            artifact,
            launch,
            required_flags,
            desired,
            role_catalog_image=role_catalog_image,
            issues=issues,
        )
        or packaged
    )
    entrypoint_unverified = any(
        reason.code == 'router_entrypoint_unverified' and reason.role == role.name
        for reason in issues
    )
    verified_native_bundle = verified_native_router_bundle(
        artifact, bundle, standalone=role_catalog_image
    )
    unverified_role_custom_image = (
        role_image_override and bundle is None and artifact is not None
    )
    if (
        name == 'sgl-router'
        and not verified_native_bundle
        and not entrypoint_unverified
        and not unverified_role_custom_image
        and (
            not bundle
            or bundle.cli_flags is None
            or bundle.launch_mode != 'native_binary'
            or not set(required_flags) <= set(bundle.cli_flags)
        )
    ):
        reason = PDResolutionReason(
            code='sglang_router_bundle_unverified',
            message='Native SGLang Router requires a verified executable.',
            role=role.name,
        )
        if artifact is not None:
            issues.append(reason)
        else:
            raise PDRoleConflict(
                reason.code,
                reason.message,
                reason.role,
                reason.setting,
                params=reason.params,
            )
    if (
        router.vllm_kv_events
        and not verified_native_bundle
        and not entrypoint_unverified
        and not unverified_role_custom_image
        and (
            bundle is None
            or bundle.launch_mode != "native_binary"
            or not _vllm_event_router_flags(router) <= set(bundle.cli_flags or [])
        )
    ):
        reason = PDResolutionReason(
            code="router_kv_events_unverified",
            message="KV Events require a verified native vLLM Router executable.",
            role=role.name,
        )
        if artifact is not None:
            issues.append(reason)
        else:
            raise PDRoleConflict(
                reason.code,
                reason.message,
                reason.role,
                reason.setting,
                params=reason.params,
            )
    if (
        "--epd-config" in peer_flags
        and not verified_native_bundle
        and not entrypoint_unverified
        and not unverified_role_custom_image
        and (
            bundle is None
            or bundle.launch_mode != "native_binary"
            or "--epd-config" not in (bundle.cli_flags or [])
        )
    ):
        reason = PDResolutionReason(
            code="epd_native_router_required",
            message="E/P/D needs a verified native vLLM Router that supports --epd-config.",
            role=role.name,
        )
        if artifact is not None:
            issues.append(reason)
        else:
            raise PDRoleConflict(
                reason.code,
                reason.message,
                reason.role,
                reason.setting,
                params=reason.params,
            )
    bundled = bundle.version if bundle else None
    if (
        name == 'SGLang Model Gateway'
        and bundled is None
        and artifact
        and artifact.dependencies.get('sgl-router')
        and not artifact.dependencies.get('sglang-router')
    ):
        issues.append(
            PDResolutionReason(
                code='sglang_gateway_missing',
                message=(
                    'Engine image does not include SGLang Model Gateway; '
                    'use a custom Router image or sgl-router.'
                ),
                role=role.name,
            )
        )
    if not image_override and name != 'Custom':
        if bundled is None and (not artifact or artifact.bundles is None):
            bundled = _artifact_bundle_version(name, engine)
        if bundled is None and name == 'SGLang Model Gateway' and artifact:
            # The package identifies which Gateway version may be selected.
            # CLI verification is handled separately.
            bundled = (artifact.dependencies or {}).get(_ROUTER_DEPENDENCIES[name])
        if role.backend_version and role.backend_version != bundled:
            raise PDRoleConflict(
                'version_not_found',
                f'Bundled Router version {role.backend_version!r} is unavailable.',
                role.name,
                params={
                    'variant': 'bundled_router',
                    'version': str(role.backend_version),
                },
            )
    return bundle, bundled
