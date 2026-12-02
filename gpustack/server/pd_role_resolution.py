"""Resolve a PD role's backend, artifact and launch defaults."""

import json
import re
import shlex
from pathlib import PurePosixPath
from typing import Dict, List, Optional, Tuple

from gpustack_runner.runner import Runner

from gpustack.schemas.inference_backend import (
    BackendBundle,
    InferenceBackend,
    VersionConfig,
    is_built_in_pd_router,
    is_kv_conductor_backend,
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
    PDResolvedRole,
    VLLM_KV_EVENT_WRAPPER,
)
from gpustack.schemas.pd_modes import (
    PDPortSpec,
    PDPortScopeEnum,
    PDRecipeRevision,
    PDRouter,
)
from gpustack.utils.command import safe_split
from gpustack.utils.motor_kv_conductor import (
    MOTOR_ARM64_MANIFEST,
    MOTOR_IMAGE,
    MOTOR_IMAGE_INDEX,
    MOTOR_MANIFEST_IMAGE,
)
from gpustack.utils.pd_router_command import (
    is_router_command_template,
    validate_router_command_template,
)
from gpustack.utils.pd_router_membership import router_peer_defaults
from gpustack.utils.pd_router_launch import (
    LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
    LEGACY_NATIVE_VLLM_ROUTER_INDEX,
    LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS,
    LEGACY_NATIVE_VLLM_ROUTER_VERSION,
    NATIVE_VLLM_ROUTER_AMD64_IMAGE,
    NATIVE_VLLM_ROUTER_AMD64_MANIFEST,
    NATIVE_VLLM_ROUTER_IMAGE,
    NATIVE_VLLM_ROUTER_VERSION,
    is_native_vllm_router_selection,
    native_vllm_router_image_version,
)
from gpustack.utils.version import version_in_range
from gpustack.validation.pd.effective import (
    PDRoleConflict,
    argument_groups,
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
_SGLANG_NATIVE_ROUTER_VERSION = '0.1.0'
_SGLANG_PACKAGED_ROUTER_FLAGS = _SGLANG_NATIVE_ROUTER_FLAGS | {
    '--cache-affinity-min-matched-tokens',
    '--chat-routing',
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
_VLLM_NATIVE_ROUTER_PACKAGE = 'vllm-router-native'
_VLLM_NATIVE_ROUTER_ENTRYPOINT = '/usr/local/bin/vllm-router'
_VLLM_PACKAGED_ROUTER_FLAGS = _VLLM_EVENT_ROUTER_FLAGS | {
    '--decode',
    '--epd-config',
    '--prefill',
}
_VLLM_NATIVE_ROUTER_IMAGES = {
    NATIVE_VLLM_ROUTER_VERSION: NATIVE_VLLM_ROUTER_IMAGE,
    LEGACY_NATIVE_VLLM_ROUTER_VERSION: LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
}


def _standalone_router_artifact(image: str, platform: Optional[str]) -> PDImageArtifact:
    """Attach known platform and entrypoint evidence to a Router image."""
    from gpustack.server.motor_config import (
        MOTOR_ENTRYPOINT,
        MOTOR_IMAGE_PLATFORM,
        MOTOR_PROGRAM_VERSION,
    )

    if image in (MOTOR_IMAGE, MOTOR_MANIFEST_IMAGE) and (
        platform is None or platform.startswith(MOTOR_IMAGE_PLATFORM)
    ):
        return PDImageArtifact(
            image_name=image,
            platform=MOTOR_IMAGE_PLATFORM,
            manifest_digest=MOTOR_ARM64_MANIFEST,
            index_digest=MOTOR_IMAGE_INDEX,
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
    _, _, requested = reference.partition('@')
    if platform:
        platform = "/".join(platform.split("/")[:2])
    manifest = index = None
    if version == LEGACY_NATIVE_VLLM_ROUTER_VERSION:
        if requested in LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS.values() and not platform:
            platform = next(
                key
                for key, digest in LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS.items()
                if digest == requested
            )
        manifest = LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS.get(platform)
        index = LEGACY_NATIVE_VLLM_ROUTER_INDEX
        if not manifest or (requested and requested not in (manifest, index)):
            return PDImageArtifact(image_name=image)
    elif reference == NATIVE_VLLM_ROUTER_AMD64_IMAGE or (
        requested == NATIVE_VLLM_ROUTER_AMD64_MANIFEST
    ):
        if platform not in (None, 'linux/amd64'):
            raise PDRoleConflict(
                'router_image_platform_mismatch',
                f'The selected Router image requires linux/amd64, got {platform}.',
                'router',
                'image_name',
            )
        platform = 'linux/amd64'
        manifest = NATIVE_VLLM_ROUTER_AMD64_MANIFEST
    return PDImageArtifact(
        image_name=image,
        platform=platform,
        manifest_digest=manifest,
        index_digest=index,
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
        artifact.manifest_digest
        and probe.schema_version == 1
        and probe.status == "complete"
        and probe.platform == artifact.platform
        and probe.image_manifest_digest == artifact.manifest_digest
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
        and probe.image_manifest_digest == artifact.manifest_digest
        and required <= set(probe.checked)
    ):
        return False
    return None


def _unambiguous_runner(matches: List[Runner], role: RoleSpec) -> Optional[Runner]:
    identities = {
        (
            runner.platform,
            runner.docker_image.removeprefix('docker.io/'),
            getattr(runner, 'image_manifest_digest', None),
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
    config: VersionConfig, backend: Optional[InferenceBackend], fallback: List[str]
) -> Tuple[List[str], str]:
    if config.default_backend_param is not None:
        return config.default_backend_param, 'backend_version'
    if backend and backend.default_backend_param is not None:
        return backend.default_backend_param, 'backend_default'
    return fallback, 'recipe'


def _command(
    role_command: Optional[str],
    config: VersionConfig,
    backend: Optional[InferenceBackend],
) -> Tuple[Optional[str], str, Optional[List[str]]]:
    if role_command and role_command.strip():
        return role_command, 'role', None
    entrypoint = config.entrypoint or (backend.default_entrypoint if backend else None)
    args = shlex.split(entrypoint) if entrypoint else None
    if config.run_command and config.run_command.strip():
        return config.run_command, 'backend_version', args
    if backend and backend.default_run_command and backend.default_run_command.strip():
        return backend.default_run_command, 'backend_default', args
    return None, 'image_entrypoint', args


def _named_ports(
    role: RoleSpec, recipe: List[PDPortSpec], version: Optional[List[PDPortSpec]]
) -> List[PDPortSpec]:
    ports = {port.name: port for port in recipe}
    for port in version or []:
        declared = ports.get(port.name)
        if declared and declared != port:
            # The version can repeat a named port declaration without specifying
            # which channel the recipe uses to pass it to the program.
            if declared.count == port.count and declared.scope == port.scope:
                continue
            raise PDRoleConflict(
                'port_conflict',
                f'Named port {port.name!r} conflicts with the recipe.',
                role.name,
                port.name,
            )
        if port.scope != PDPortScopeEnum.INSTANCE:
            raise PDRoleConflict(
                'unsupported_port_scope',
                f'Named port {port.name!r} needs instance scope.',
                role.name,
                port.name,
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
    *,
    merge_recipe_defaults: bool = False,
    use_backend_health: bool = True,
) -> PDResolvedRole:
    defaults, source = _defaults(config, backend, fallback)
    resolved.backend_parameters, resolved.parameter_sources = resolve_parameters(
        role,
        model,
        defaults=defaults,
        default_source=source,
        required=required,
        recipe_defaults=(
            fallback if merge_recipe_defaults and source != 'recipe' else None
        ),
    )
    resolved.env, resolved.env_sources = resolve_environment(
        role,
        model,
        backend=(backend.default_env or {}) if backend else {},
        version=config.env or {},
        required=resolved.required_env,
    )
    resolved.capabilities = config.capabilities or []
    resolved.health_check_path = (
        config.health_check_path
        or (backend.health_check_path if backend and use_backend_health else None)
        or resolved.health_check_path
    )
    resolved.common_parameters = (
        config.common_parameters
        if config.common_parameters is not None
        else (backend.common_parameters or []) if backend else []
    )
    return resolved


def _validate_nixl_connector_override(
    role: str, parameters: List[str], connector: Dict
) -> None:
    overrides = [
        tokens
        for flag, tokens in argument_groups(parameters)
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
                        )
                return
    raise PDRoleConflict(
        'invalid_connector_override',
        'Set exactly one --kv-transfer-config JSON object for this role.',
        role,
        '--kv-transfer-config',
    )


def resolve_engine_role(
    model: ModelSpecBase,
    role: RoleSpec,
    revision: PDRecipeRevision,
    backends: Dict[str, InferenceBackend],
    runner_catalog: Dict[str, List[Runner]],
) -> Tuple[PDResolvedRole, bool]:
    name = role_backend_field(role, 'backend', get_backend(model))
    backend = backends.get(name)
    if is_kv_conductor_backend(name, getattr(backend, 'version_configs', None)):
        raise PDRoleConflict(
            'conductor_backend_role_mismatch',
            'A KV Conductor backend can only be used in the KV Conductor role.',
            role.name,
            'backend',
        )
    runners = runner_catalog.get(role.name, runner_catalog.get(name, []))
    requested = role_backend_field(role, 'backend_version', model.backend_version)
    role_image = role_backend_field(role, 'image_name', model.image_name)
    if role_image and requested:
        raise PDRoleConflict(
            'image_and_version',
            f"Role '{role.name}' cannot set an image and pin a version.",
            role.name,
        )
    version_range = (
        revision.requires.get(role.name) or revision.mode_spec.backend_versions
    )
    image_runner = _runner_for_image(runners, role_image, role) if role_image else None
    selected, config = _select_version(
        role,
        backend,
        image_runner.service_version if image_runner else requested,
        runners,
        version_range,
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
    command, source, entrypoint = _command(
        role_backend_field(role, 'run_command', model.run_command),
        config,
        backend,
    )
    settings = revision.mode_spec.role(role.name)
    args = settings.args if settings else []
    required = {flag: 'recipe' for flag, _ in argument_groups(args) if flag}
    if settings and settings.connector:
        required['--kv-transfer-config'] = 'recipe'
    resolved = PDResolvedRole(
        backend=name,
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
        ports=_named_ports(role, settings.ports if settings else [], config.ports),
    )
    editable_nixl = (
        revision.mode_spec.name == 'vllm-nixl'
        and name == 'vLLM'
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
    if revision.mode_spec.router and revision.mode_spec.router.sglang_kv_events:
        _check_sglang_events_engine(role, resolved)
    return resolved, not role_image or image_runner is not None


def _has_stock_vllm_discovery_version(prefill: PDResolvedRole) -> bool:
    return bool(
        prefill.backend == BackendEnum.VLLM
        and prefill.backend_version
        and version_in_range(
            prefill.backend_version, _VLLM_STOCK_EVENT_DISCOVERY_VERSIONS
        )
    )


def finalize_vllm_event_prefill(
    revision: PDRecipeRevision,
    role: RoleSpec,
    prefill: PDResolvedRole,
    router: PDResolvedRole,
    *,
    version_known: bool,
) -> PDRecipeRevision:
    """Choose the Prefill discovery protocol required by the resolved Router."""
    if not revision.mode_spec.router.vllm_kv_events:
        return revision

    prefill.capabilities = [
        flag for flag in prefill.capabilities if flag not in _VLLM_EVENT_ENGINE_FLAGS
    ]
    stock = router.bundle and router.bundle.version == NATIVE_VLLM_ROUTER_VERSION
    if stock:
        if (
            not version_known
            or prefill.image_source not in ('runner', 'role', 'deployment')
            or not _has_stock_vllm_discovery_version(prefill)
        ):
            raise PDRoleConflict(
                'feature_capability_unavailable',
                'Router 0.1.18 needs a known vLLM 0.31.0 or newer Prefill image '
                'for KV Event Routing.',
                role.name,
                'kv_event_routing',
            )
    elif not _has_vllm_discovery_evidence(prefill.artifact):
        return revision

    if prefill.run_command or prefill.entrypoint not in (None, ['vllm', 'serve']):
        raise PDRoleConflict(
            'vllm_events_managed_command_required',
            'vLLM KV Events needs the managed Prefill command to expose cache metadata.',
            role.name,
            'run_command',
        )
    prefill.capabilities.extend(_VLLM_EVENT_ENGINE_FLAGS)
    if stock:
        return _enable_stock_vllm_discovery(revision, role, prefill)
    prefill.entrypoint = [VLLM_KV_EVENT_WRAPPER, 'serve']
    prefill.command_source = 'recipe'
    return revision


def _enable_stock_vllm_discovery(
    revision: PDRecipeRevision, role: RoleSpec, prefill: PDResolvedRole
) -> PDRecipeRevision:
    must_have = {
        _VLLM_SCALE_OUT_FLAG: [_VLLM_SCALE_OUT_FLAG],
        _VLLM_HASH_ALGORITHM_FLAG: [_VLLM_HASH_ALGORITHM_FLAG, 'sha256_cbor'],
        '--enable-prefix-caching': ['--enable-prefix-caching'],
    }
    flags = argument_groups(prefill.backend_parameters)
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
    mode = revision.mode_spec.model_copy(deep=True)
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
    return revision.model_copy(update={'mode_spec': mode})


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


def _check_sglang_events_engine(role: RoleSpec, resolved: PDResolvedRole) -> None:
    incompatible = {
        '--disable-radix-cache',
        '--skip-tokenizer-init',
        '--tokenizer',
        '--tokenizer-path',
        '--tokenizer-revision',
    } & {flag for flag, _ in argument_groups(resolved.backend_parameters)}
    if incompatible:
        raise PDRoleConflict(
            'sglang_events_tokenizer_mismatch',
            'SGLang KV Events requires the deployment tokenizer and radix cache.',
            role.name,
            sorted(incompatible)[0],
        )
    artifact = resolved.artifact
    if (
        resolved.image_source != 'runner'
        or not artifact
        or resolved.backend_version != '0.5.23'
        or (
            not artifact.manifest_digest
            and artifact.dependencies.get('sgl-router') != _SGLANG_NATIVE_ROUTER_VERSION
        )
    ):
        raise PDRoleConflict(
            'sglang_events_engine_unverified',
            'SGLang KV Events requires a supported 0.5.23 Runner image.',
            role.name,
        )
    if role.name == 'prefill':
        resolved.capabilities = list(
            dict.fromkeys([*resolved.capabilities, 'kv_events', 'kv_event_discovery'])
        )


def _declared_bundle_version(
    router: str, engine: PDResolvedRole, backends: Dict[str, InferenceBackend]
) -> Optional[str]:
    if engine.artifact and engine.artifact.dependencies:
        observed = engine.artifact.dependencies.get(_ROUTER_DEPENDENCIES.get(router))
        if observed:
            return observed
    if engine.image_source != 'runner':
        return None
    backend = backends.get(engine.backend)
    config = (
        backend.version_configs.root.get(engine.backend_version) if backend else None
    )
    bundle = (config.bundles or {}).get(router) if config else None
    return bundle.version if isinstance(bundle, BackendBundle) else bundle


def _observed_router_bundle(
    role: RoleSpec,
    name: str,
    artifact: Optional[PDImageArtifact],
    entrypoint: List[str],
    required_flags: List[str],
    desired_version: Optional[str],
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
        and (desired_version is None or bundle.version == desired_version)
        and (bundle.cli_flags is None or set(required_flags) <= set(bundle.cli_flags))
    ]
    if len(matches) != 1:
        qualifier = 'several' if matches else 'no'
        raise PDRoleConflict(
            'router_entrypoint_unverified',
            f'The image records {qualifier} matching Router entrypoints and CLI capabilities.',
            role.name,
        )
    return matches[0]


def _packaged_native_router(
    name: str,
    artifact: Optional[PDImageArtifact],
    entrypoint: List[str],
    desired_version: Optional[str],
) -> Optional[PDBundleArtifact]:
    """Resolve the pinned executables checked by the standard Runner build."""
    if not artifact or len(entrypoint) != 1:
        return None
    executable = entrypoint[0]
    if name == 'vLLM Router' and executable == _VLLM_NATIVE_ROUTER_ENTRYPOINT:
        package = _VLLM_NATIVE_ROUTER_PACKAGE
        version = artifact.dependencies.get(package)
        if version not in _VLLM_NATIVE_ROUTER_IMAGES:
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


def built_in_router_version_configs(
    name: str, runners: List[Runner], *, include_gateway_dependencies: bool = False
) -> Dict[str, VersionConfig]:
    """Advertise known Router programs without choosing a deployment artifact."""
    if name == 'vLLM Router':
        return {
            version: VersionConfig(
                image_name=image,
                entrypoint=_VLLM_NATIVE_ROUTER_ENTRYPOINT,
                built_in_frameworks=['cpu'],
            )
            for version, image in _VLLM_NATIVE_ROUTER_IMAGES.items()
        }
    if name == 'MindIE-Motor':
        from gpustack.server.motor_config import (
            MOTOR_ENTRYPOINT,
            MOTOR_PROGRAM_VERSION,
        )

        return {
            MOTOR_PROGRAM_VERSION: VersionConfig(
                image_name=MOTOR_IMAGE,
                entrypoint=shlex.join(MOTOR_ENTRYPOINT),
                built_in_frameworks=['cpu'],
                capabilities=['conductor_query', 'metrics', 'models_endpoint'],
            )
        }

    versions: Dict[str, set] = {}
    key = _ROUTER_DEPENDENCIES.get(name)
    for runner in runners:
        if (
            name == 'sgl-router'
            and (runner.dependencies or {}).get(key) == _SGLANG_NATIVE_ROUTER_VERSION
        ):
            versions.setdefault(_SGLANG_NATIVE_ROUTER_VERSION, set()).add(
                runner.backend
            )
        if include_gateway_dependencies and name == 'SGLang Model Gateway':
            if version := (runner.dependencies or {}).get(key):
                # Older Runner metadata names this dependency without probing its CLI.
                versions.setdefault(version, set()).add(runner.backend)
        if not (
            key and runner.platform and getattr(runner, 'image_manifest_digest', None)
        ):
            continue
        for data in getattr(runner, 'bundles', None) or []:
            bundle = PDBundleArtifact.model_validate(data, from_attributes=True)
            if bundle.name != key:
                continue
            if name == 'sgl-router' and (
                bundle.launch_mode != 'native_binary'
                or not _entrypoint_matches('sgl-router', bundle)
                or bundle.args
                or not _SGLANG_NATIVE_ROUTER_FLAGS <= set(bundle.cli_flags or [])
            ):
                continue
            if name == 'SGLang Model Gateway' and (
                not _entrypoint_matches('python3', bundle)
                or bundle.args != ['-m', 'sglang_router.launch_router']
            ):
                continue
            versions.setdefault(bundle.version, set()).add(runner.backend)
    return {
        version: VersionConfig(built_in_frameworks=sorted(frameworks))
        for version, frameworks in versions.items()
    }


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
    authored = dict(argument_groups(safe_split(command))) if command else {}
    for flag in authored.keys() & required.keys():
        if flag not in groups or _flag_values(authored[flag]) != _flag_values(
            groups[flag]
        ):
            raise PDRoleConflict(
                'router_command_conflict',
                f'Router base command conflicts with {flag!r}.',
                role.name,
                flag,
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


def _router_catalog_selection(
    role: RoleSpec,
    router_name: str,
    backends: Dict[str, InferenceBackend],
) -> Tuple[Optional[InferenceBackend], bool]:
    if is_native_vllm_router_selection(role):
        return None, False
    backend = backends.get(role.backend or router_name)
    if is_kv_conductor_backend(role.backend, getattr(backend, 'version_configs', None)):
        raise PDRoleConflict(
            'conductor_backend_role_mismatch',
            'A KV Conductor backend can only be used in the KV Conductor role.',
            role.name,
            'backend',
        )
    if (
        not backend
        or not backend.is_built_in
        or not is_built_in_pd_router(backend.backend_name)
    ):
        return backend, False
    if role.backend and role.backend_version in backend.version_configs.root:
        return backend, False

    # Catalog cards expose Router identity. Bundle versions and inherited
    # launch settings come from the selected recipe and the actual engine.
    return None, (
        role.backend == router_name == 'vLLM Router'
        and role.backend_version in (None, *_VLLM_NATIVE_ROUTER_IMAGES)
    )


def _recipe_router_image(router: PDRouter) -> Optional[str]:
    image = router.image
    if not image or "{{" in image:
        return None
    if router.adapter == "motor_v1" and image == MOTOR_MANIFEST_IMAGE:
        # The released recipe records the observed artifact identity.
        return MOTOR_IMAGE
    return image


def _vllm_router_fallback_image(
    router: PDRouter,
    engine: PDResolvedRole,
    version: Optional[str],
    official: bool,
    recipe_image: Optional[str],
) -> Optional[str]:
    """Select the bundled recipe's standalone fallback for new resolutions."""
    if not (
        official
        or recipe_image in _VLLM_NATIVE_ROUTER_IMAGES.values()
        or (router.vllm_kv_events and version is None)
    ):
        return recipe_image
    if version:
        return _VLLM_NATIVE_ROUTER_IMAGES.get(version, recipe_image)
    if (
        router.vllm_kv_events
        and not _has_stock_vllm_discovery_version(engine)
        and _has_vllm_discovery_evidence(engine.artifact)
    ):
        return LEGACY_NATIVE_VLLM_ROUTER_IMAGE
    return NATIVE_VLLM_ROUTER_IMAGE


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


def resolve_router_role(
    model: ModelSpecBase,
    role: RoleSpec,
    revision: PDRecipeRevision,
    router_name: str,
    backends: Dict[str, InferenceBackend],
    engine: PDResolvedRole,
    *,
    worker_platform: Optional[str] = None,
) -> Tuple[PDResolvedRole, Optional[str]]:
    router = revision.mode_spec.router
    managed = router_name != 'Custom'
    backend, official = _router_catalog_selection(role, router_name, backends)
    if role.backend and role.backend not in (router_name, 'Custom') and backend is None:
        raise PDRoleConflict(
            'backend_not_found', 'Selected Router backend is unavailable.', role.name
        )
    selected, config = (
        _select_version(role, backend, role.backend_version, [], None)
        if backend
        else (None, VersionConfig())
    )
    compatibility = config.pd_router
    if managed and role.backend and role.backend not in (router_name, 'Custom'):
        if not compatibility or compatibility.compatible_with != router_name:
            raise PDRoleConflict(
                'router_incompatible',
                f'Selected Router does not declare compatibility with {router_name}.',
                role.name,
            )
    recipe_image = _recipe_router_image(router)
    version = role.backend_version or selected
    if router_name == 'vLLM Router':
        recipe_image = _vllm_router_fallback_image(
            router, engine, version, official, recipe_image
        )
    packaged_version = (
        engine.artifact.dependencies.get(_VLLM_NATIVE_ROUTER_PACKAGE)
        if engine.artifact
        else None
    )
    use_packaged_native = bool(
        router_name == 'vLLM Router'
        and recipe_image in (None, *_VLLM_NATIVE_ROUTER_IMAGES.values())
        and not (role.image_name or config.image_name)
        and packaged_version in _VLLM_NATIVE_ROUTER_IMAGES
        and version in (None, packaged_version)
    )
    image = (
        role.image_name
        or config.image_name
        or (None if use_packaged_native else recipe_image)
    )
    if image and role.image_name and role.backend_version:
        raise PDRoleConflict(
            'image_and_version',
            'Router cannot set an image and pin a version.',
            role.name,
        )
    artifact = _router_image_artifact(image, engine, worker_platform)
    image_source = (
        "role"
        if role.image_name
        else (
            "backend_version"
            if config.image_name
            else "recipe" if image else "engine" if artifact else None
        )
    )
    command, source, entrypoint = _command(role.run_command, config, backend)
    entrypoint = [_VLLM_NATIVE_ROUTER_ENTRYPOINT] if use_packaged_native else entrypoint
    if router.adapter == "motor_v1" and command:
        raise PDRoleConflict(
            "motor_command_managed",
            "Motor Coordinator uses a managed configuration and command.",
            role.name,
            "run_command",
        )
    if managed and role.run_command:
        raise PDRoleConflict(
            'managed_router_command_override',
            'A full Router command requires custom transport.',
            role.name,
            'run_command',
        )
    bundle, bundled, upstream = _resolve_router_bundle(
        role,
        router_name,
        backends,
        engine,
        router,
        artifact,
        entrypoint,
        selected,
        compatibility.upstream_version if compatibility else None,
        image_override=bool(image),
        declared=bool(
            compatibility
            and compatibility.compatible_with == router_name
            and config.image_name
            and entrypoint
        ),
    )
    if router.adapter == "motor_v1" and bundle is None:
        raise PDRoleConflict(
            "motor_artifact_unverified",
            "Motor requires the verified ARM64 Coordinator artifact.",
            role.name,
            "image_name",
        )
    if not managed and not (command or entrypoint):
        raise PDRoleConflict(
            'router_command_required',
            'Custom transport needs a Router command.',
            role.name,
            'run_command',
        )
    ports = _named_ports(role, router.ports, config.ports)
    required_args, required = _managed_router_args(role, router, command, ports)
    default_args = [token for item in router.tunable_args for token in item.tokens]
    resolved = PDResolvedRole(
        backend=role.backend or router_name,
        backend_version=selected or bundled,
        image_name=artifact.image_name if artifact else None,
        image_source=image_source,
        run_command=command,
        command_source='recipe' if managed and not (command or entrypoint) else source,
        entrypoint=(
            [bundle.entrypoint, *bundle.args]
            if bundle
            else entrypoint or (router.entrypoint if managed else None)
        ),
        artifact=artifact,
        bundle=bundle,
        health_check_path=(
            config.health_check_path
            or (backend.health_check_path if backend is not None else None)
            or router.health_path
        ),
        ports=ports,
        required_args=required_args,
        required_env=router.env,
        peer_defaults=router_peer_defaults(router),
    )
    if router.adapter == "motor_v1":
        role = role.model_copy(update={"env_mode": "replace"})
    definition = backends.get(router_name)
    catalog_definition = (
        definition
        if definition and definition.is_built_in and is_built_in_pd_router(router_name)
        else None
    )
    resolved = _compose_role(
        model,
        role,
        backend or catalog_definition,
        config,
        resolved,
        required,
        default_args,
        merge_recipe_defaults=(
            catalog_definition is not None
            and (backend is None or backend is catalog_definition)
        ),
        use_backend_health=backend is not None,
    )
    if router.adapter == "motor_v1":
        from gpustack.utils.motor_parameters import (
            parse_motor_parameters,
            validate_motor_environment,
        )

        parse_motor_parameters(resolved.backend_parameters)
        validate_motor_environment(resolved.env)
        resolved.capabilities = list(
            dict.fromkeys([*resolved.capabilities, "conductor_query"])
        )
    if router.vllm_kv_events:
        resolved.capabilities = list(
            dict.fromkeys([*resolved.capabilities, "kv_event_routing"])
        )
    if router.sglang_kv_events:
        resolved.capabilities = list(
            dict.fromkeys([*resolved.capabilities, 'kv_event_routing'])
        )
    if is_router_command_template(command):
        validate_router_command_template(
            command, env={**resolved.env, **resolved.required_env}
        )
    return resolved, upstream


def _resolve_router_bundle(
    role,
    name,
    backends,
    engine,
    router,
    artifact,
    entrypoint,
    selected,
    upstream,
    *,
    image_override: bool,
    declared: bool,
):
    peer_flags = [arg.flag for arg in router.peers.json_args] if router.peers else []
    required_flags = [*router.membership_api.requires_args, *peer_flags]
    if router.vllm_kv_events:
        required_flags = sorted(set(required_flags) | _VLLM_EVENT_ROUTER_FLAGS)
    if name == 'sgl-router':
        required_flags = sorted(
            _SGLANG_NATIVE_ROUTER_FLAGS
            | {flag for flag, _ in argument_groups(router.connection_args) if flag}
        )
    desired = upstream or selected or role.backend_version
    launch = entrypoint or router.entrypoint
    packaged = _packaged_native_router(name, artifact, launch, desired)
    # The native package key identifies the executable in a standard Runner.
    bundle = (
        packaged
        if name == 'vLLM Router' and packaged
        else _observed_router_bundle(
            role, name, artifact, launch, required_flags, desired
        )
        or packaged
    )
    if (
        name == 'sgl-router'
        and not (declared and not router.sglang_kv_events and bundle is None)
        and (
            not bundle
            or bundle.cli_flags is None
            or bundle.launch_mode != 'native_binary'
            or not set(required_flags) <= set(bundle.cli_flags)
        )
    ):
        raise PDRoleConflict(
            'sglang_router_bundle_unverified',
            'Native SGLang Router requires the packaged executable '
            'or a compatible backend declaration.',
            role.name,
        )
    if router.vllm_kv_events and (
        bundle is None
        or bundle.launch_mode != "native_binary"
        or not _VLLM_EVENT_ROUTER_FLAGS <= set(bundle.cli_flags or [])
    ):
        raise PDRoleConflict(
            "router_kv_events_unverified",
            "KV Events require a verified native vLLM Router executable.",
            role.name,
        )
    if "--epd-config" in peer_flags and (
        bundle is None
        or bundle.launch_mode != "native_binary"
        or "--epd-config" not in (bundle.cli_flags or [])
    ):
        raise PDRoleConflict(
            "epd_native_router_required",
            "E/P/D needs a verified native vLLM Router that supports --epd-config.",
            role.name,
        )
    bundled = bundle.version if bundle else None
    if (
        name == 'SGLang Model Gateway'
        and bundled is None
        and artifact
        and artifact.dependencies.get('sgl-router')
        and not artifact.dependencies.get('sglang-router')
    ):
        raise PDRoleConflict(
            'sglang_gateway_missing',
            'Choose a custom Router backend using a released image '
            'with SGLang Model Gateway.',
            role.name,
        )
    if not image_override and name != 'Custom':
        if bundled is None and (not artifact or artifact.bundles is None):
            bundled = _declared_bundle_version(name, engine, backends)
        if bundled is None and name == 'SGLang Model Gateway' and artifact:
            # The package identifies which Gateway version may be selected.
            # CLI verification is handled separately.
            bundled = (artifact.dependencies or {}).get(_ROUTER_DEPENDENCIES[name])
        if not selected and role.backend_version and role.backend_version != bundled:
            raise PDRoleConflict(
                'version_not_found',
                f'Bundled Router version {role.backend_version!r} is unavailable.',
                role.name,
            )
        if selected and (upstream or selected) != bundled:
            raise PDRoleConflict(
                'router_bundle_mismatch',
                'The engine image does not declare the selected Router bundle.',
                role.name,
            )
    return bundle, bundled, upstream or selected or bundled
