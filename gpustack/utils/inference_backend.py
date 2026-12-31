"""Resolve backend definitions within the deployment owner's scope."""

import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.inference_backend import (
    InferenceBackend,
    VersionConfig,
    VersionConfigDict,
    is_built_in_backend,
)
from gpustack.utils.command import BackendSeed
from gpustack.schemas.models import (
    BackendEnum,
    BackendSourceEnum,
    ModelSpecBase,
    RoleNameEnum,
    frozen_backend_family,
    get_backend,
    is_frozen_pd_role,
    role_backend_field,
)

logger = logging.getLogger(__name__)

ScopedBackendFamilies = Mapping[Optional[int], Mapping[str, str]]

_IDENTITY_FIELDS = {
    'backend_name',
    'owner_principal_id',
    'version_configs',
    'id',
    'created_at',
    'updated_at',
    'deleted_at',
}


def _declared_frameworks(config: VersionConfig) -> Set[str]:
    return {
        value.strip().lower()
        for value in [config.custom_framework, *(config.built_in_frameworks or [])]
        if value and value.strip()
    }


def version_config_supports_framework(
    config: VersionConfig, gpu_type: Optional[str]
) -> bool:
    """Require explicit runtime support when selecting a Worker or recipe version."""
    frameworks = _declared_frameworks(config)
    return "cpu" in frameworks or (gpu_type or "").strip().lower() in frameworks


def version_config_frameworks(config: VersionConfig) -> Set[str]:
    """Return the accelerator frameworks required by a configured image."""
    frameworks = _declared_frameworks(config)
    # CPU images and unspecified frameworks impose no catalog or PD restriction.
    return set() if "cpu" in frameworks else frameworks


def version_config_matches_worker_gpu_types(
    version_config: VersionConfig,
    worker_gpu_types: Optional[Set[str]],
) -> bool:
    """Keep all versions until a Worker has reported its inventory."""
    if worker_gpu_types is None:
        return True
    frameworks = version_config_frameworks(version_config)
    return not frameworks or not frameworks.isdisjoint(worker_gpu_types)


def merge_backend_definitions(
    platform: Optional[InferenceBackend], owner: Optional[InferenceBackend]
) -> Optional[InferenceBackend]:
    """Merge one owner's overrides over Platform defaults without mutating rows."""
    if owner is None:
        return platform
    if platform is None:
        return owner
    # A pydantic copy of a table model shares its SQLAlchemy InstanceState.
    # Revalidation creates a transient object that cannot dirty the source row.
    merged = InferenceBackend.model_validate(owner.model_dump())
    for name in type(owner).model_fields:
        if name not in _IDENTITY_FIELDS and getattr(merged, name) is None:
            setattr(merged, name, getattr(platform, name))
    # Shared catalogs use union semantics: an Org's disabled override must not
    # hide a Platform-enabled backend or its shared versions.
    merged.enabled = bool(owner.enabled) or bool(platform.enabled)
    merged.is_built_in = owner.is_built_in or platform.is_built_in
    merged.version_configs = VersionConfigDict(
        root={
            **(platform.version_configs.root if platform.version_configs else {}),
            **(owner.version_configs.root if owner.version_configs else {}),
        }
    )
    return merged


def versioned_run_command(
    definition: InferenceBackend,
    version: Optional[str],
    *,
    family_backend: bool,
) -> Tuple[Optional[str], Optional[str]]:
    """Select the launch command and version when the model has no override."""
    if not version and not family_backend:
        return None, version

    try:
        config, version = definition.get_version_config(version)
    except Exception:
        # Preserve the Worker's exact-key fallback for unavailable versions.
        config = definition.version_configs.root.get(version)

    command = None
    if config and (
        config.built_in_frameworks is None
        or family_backend
        or definition.backend_source == BackendSourceEnum.COMMUNITY
    ):
        command = config.run_command
    if not command and family_backend:
        command = definition.default_run_command
    return command, version


def extract_definition_launch_config(
    definition: Any,
    backend_name: str,
    version: Optional[str],
    family_backend: bool,
    image_name: Optional[str] = None,
    *,
    use_worker_entrypoint: bool = False,
) -> Tuple[List[str], Optional[str], Dict[str, Any], Optional[str]]:
    """Extract ``(entrypoint_args, run_command, backend_env, resolved_custom_version)``."""
    version_config = None
    resolved_version = version
    try:
        version_config, resolved_version = definition.get_version_config(version)
    except Exception as exc:
        logger.debug(
            "Falling back to raw version_configs for backend %s version %s: %s",
            backend_name,
            version,
            exc,
        )
        if getattr(definition, "version_configs", None) and version:
            version_config = definition.version_configs.root.get(version)

    entrypoint_args: List[str] = []
    get_entrypoint = getattr(definition, "get_container_entrypoint", None)
    if callable(get_entrypoint):
        entrypoint_args = list(get_entrypoint(resolved_version) or [])
    # The Worker uses its own entrypoint if the version lookup returns
    # none. A raw catalog default may describe a different GPU layout.
    sglang = (
        backend_name == BackendEnum.SGLANG
        or getattr(definition, "backend_family", None) == BackendEnum.SGLANG
    )
    if not entrypoint_args and not (
        (sglang or use_worker_entrypoint) and callable(get_entrypoint)
    ):
        from gpustack.utils.context_length import split_command_arguments

        raw_entrypoint = (
            getattr(version_config, "entrypoint", None) if version_config else None
        ) or getattr(definition, "default_entrypoint", None)
        entrypoint_args = split_command_arguments(raw_entrypoint)

    backend_env: Dict[str, Any] = {}
    get_env = getattr(definition, "get_backend_env", None)
    if callable(get_env):
        # A removed pin can still select the latest image and entrypoint.
        # The Worker renders the command with backend defaults in that case.
        env_version = resolved_version if version_config is not None else None
        try:
            backend_env = dict(get_env(env_version) or {})
        except Exception as exc:
            logger.warning(
                "Failed to load backend env for %s (%s): %s",
                backend_name,
                f"version {env_version}" if env_version else "backend defaults",
                exc,
            )
            backend_env = {}

    run_command: Optional[str] = None
    is_custom_version = bool(
        version_config
        and (
            version_config.built_in_frameworks is None
            or family_backend
            or getattr(definition, "backend_source", None)
            == BackendSourceEnum.COMMUNITY
        )
    )
    if (
        version or family_backend or (resolved_version and not image_name)
    ) and is_custom_version:
        run_command = version_config.run_command
    if not run_command and family_backend:
        run_command = getattr(definition, "default_run_command", None)

    resolved_custom_version = (
        resolved_version
        if (not version and not image_name and resolved_version and is_custom_version)
        else None
    )
    return entrypoint_args, run_command, backend_env, resolved_custom_version


def vllm_auto_image_version(
    model: ModelSpecBase, definition: InferenceBackend
) -> Optional[str]:
    """Read the version image selection will assign to an unpinned vLLM role."""
    if model.backend_version or model.image_name:
        return None
    get_image_name = getattr(definition, "get_image_name", None)
    if not callable(get_image_name):
        return None
    selection = get_image_name(None)
    if not isinstance(selection, tuple) or len(selection) != 2:
        return None
    image, version = selection
    return version if image and version else None


def vllm_launch_model(
    model: ModelSpecBase,
    role: Optional[str],
    definition: Optional[InferenceBackend],
) -> ModelSpecBase:
    """Attach the effective vLLM argv inputs to a role projection."""
    env = dict(model.env or {})
    command = model.run_command
    entrypoint = []
    auto_image_version = None
    if is_frozen_pd_role(model, role):
        frozen_entrypoints = getattr(model, "_frozen_pd_entrypoints", None) or {}
        entrypoint = frozen_entrypoints.get(role) or []
    elif definition is not None:
        auto_image_version = vllm_auto_image_version(model, definition)
        backend = get_backend(model)
        family_backend = not is_built_in_backend(backend)
        version = model.backend_version
        if version == "" and not model.image_name:
            version = None
        entrypoint, default_command, backend_env, _ = extract_definition_launch_config(
            definition,
            backend,
            version,
            family_backend,
            model.image_name,
            use_worker_entrypoint=True,
        )
        command = command or default_command
        if family_backend:
            env = {**backend_env, **env}
    updates = {"run_command": command}
    if auto_image_version:
        updates["backend_version"] = auto_image_version
    projected = model.model_copy(update=updates)
    projected._vllm_entrypoint_args = entrypoint
    projected._vllm_command_env = env
    return projected


async def cached_backend_definition(
    backend_name: str, owner_principal_id: Optional[int]
) -> Optional[InferenceBackend]:
    """Merge cached platform and owner definitions for one backend."""
    scopes = {
        backend.owner_principal_id: backend
        for backend in await InferenceBackend.cached_all()
        if backend.backend_name == backend_name
        and backend.owner_principal_id in (None, owner_principal_id)
    }
    owner = scopes.get(owner_principal_id) if owner_principal_id is not None else None
    return merge_backend_definitions(scopes.get(None), owner)


async def load_backend_definition(
    session: AsyncSession,
    backend_name: str,
    owner_principal_id: Optional[int],
    *,
    cached: bool = False,
) -> Optional[InferenceBackend]:
    """Load a Platform definition and its override for the given owner."""
    if cached:
        return await cached_backend_definition(backend_name, owner_principal_id)
    else:
        platform = await InferenceBackend.one_by_fields(
            session, {'backend_name': backend_name, 'owner_principal_id': None}
        )
        owner = (
            await InferenceBackend.one_by_fields(
                session,
                {
                    'backend_name': backend_name,
                    'owner_principal_id': owner_principal_id,
                },
            )
            if owner_principal_id is not None
            else None
        )
    return merge_backend_definitions(platform, owner)


def independent_engine_backends(model: ModelSpecBase) -> List[str]:
    """List distinct independent backend definitions used by the deployment."""
    names = [get_backend(model)]
    names.extend(
        role.backend
        for role in model.roles or []
        if role.backend
        and role.name
        not in (RoleNameEnum.ROUTER.value, RoleNameEnum.KV_CONDUCTOR.value)
    )
    return [name for name in dict.fromkeys(names) if not is_built_in_backend(name)]


async def load_model_backend_definitions(
    session: AsyncSession,
    model: ModelSpecBase,
    owner_principal_id: Optional[int],
    *,
    cached: bool,
) -> List[Optional[InferenceBackend]]:
    """Load distinct independent engine definitions in the given owner scope."""
    return [
        await load_backend_definition(session, name, owner_principal_id, cached=cached)
        for name in independent_engine_backends(model)
    ]


def backend_family_from_definition(
    backend_name: str,
    definition: Optional[InferenceBackend],
    *,
    role: Optional[str] = None,
) -> str:
    """Keep built-in and router identities independent of engine declarations."""
    if (
        not backend_name
        or is_built_in_backend(backend_name)
        or role in (RoleNameEnum.ROUTER.value, RoleNameEnum.KV_CONDUCTOR.value)
    ):
        return backend_name
    if definition is None or definition.backend_name != backend_name:
        return backend_name
    return definition.backend_family or backend_name


def backend_family_for_launch(
    model: ModelSpecBase,
    definition: Optional[InferenceBackend],
    *,
    role: Optional[str] = None,
) -> str:
    """Use the bound engine on a role projection, even after a catalog refresh."""
    if role not in (RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR):
        if frozen := frozen_backend_family(model):
            return frozen
    return backend_family_from_definition(get_backend(model), definition, role=role)


async def resolve_backend_family_name(
    session: AsyncSession,
    backend_name: str,
    owner_principal_id: Optional[int],
    *,
    cached: bool = True,
) -> str:
    """Resolve one engine family in the deployment owner's scope."""
    if not backend_name or is_built_in_backend(backend_name):
        return backend_name
    definition = await load_backend_definition(
        session, backend_name, owner_principal_id, cached=cached
    )
    return backend_family_from_definition(backend_name, definition)


async def load_model_backend_families(
    session: AsyncSession,
    model: ModelSpecBase,
    owner_principal_id: Optional[int] = None,
    *,
    cached: bool = True,
) -> Dict[str, BackendEnum]:
    """Return declared families for the deployment and its engine roles."""
    owner = (
        owner_principal_id
        if owner_principal_id is not None
        else getattr(model, "owner_principal_id", None)
    )
    definitions = await load_model_backend_definitions(
        session, model, owner, cached=cached
    )
    return {
        definition.backend_name: definition.backend_family
        for definition in definitions
        if definition is not None and definition.backend_family is not None
    }


async def load_model_backend_seeds(
    session: AsyncSession,
    model: ModelSpecBase,
    owner_principal_id: Optional[int] = None,
    *,
    cached: bool = True,
) -> Dict[Tuple[str, Optional[str]], BackendSeed]:
    """What each backend version of the deployment seeds, by name.

    What the worker starts the engine with where the deployment has no run
    command of its own: the gateway reads the same words, so the two cannot
    disagree about a scheduling policy a backend version names. The default
    parameters ride along for the PD plan to resolve into each role's words
    -- a plain launcher applies none -- and both halves are what the seed
    holds, whoever consumes them. A backend whose definition is not found is
    left out.
    """
    owner = (
        owner_principal_id
        if owner_principal_id is not None
        else getattr(model, "owner_principal_id", None)
    )
    roles = [
        role
        for role in (getattr(model, "roles", None) or [])
        if role.name not in (RoleNameEnum.ROUTER.value, RoleNameEnum.KV_CONDUCTOR.value)
    ]
    seeds: Dict[Tuple[str, Optional[str]], BackendSeed] = {}
    for role in roles or [None]:
        name = get_backend(model, role)
        version = (
            role_backend_field(role, "backend_version", model.backend_version)
            if role is not None
            else model.backend_version
        )
        if (name, version) in seeds:
            continue
        definition = await load_backend_definition(session, name, owner, cached=cached)
        if definition is None:
            continue
        configs = definition.version_configs.root
        if version and version not in configs:
            # A version the definition carries no configuration for -- a
            # runner-selected one, or one a catalog refresh removed after the
            # deployment was set. ``build_versioned_command_args`` resolves
            # such a plain engine strictly: it reads ``root.get(version)``,
            # finds nothing, and falls to the backend's default command (or
            # the image entrypoint), never to another version's command.
            # ``get_run_command`` would instead return the latest version's,
            # which could name a scheduling policy the running engine never
            # got -- so the seed matches the strict resolution here.
            command = definition.default_run_command or None
        else:
            try:
                command = definition.get_run_command(version) or None
            except Exception:  # noqa: BLE001 -- no default version to resolve
                command = definition.default_run_command or None
        defaults = definition.default_backend_param or []
        # The container entrypoint the worker prepends to the arguments: the
        # same call ``_get_configured_entrypoint`` makes, so a scheduling flag
        # written there -- the version's or the backend default -- is read
        # here too rather than missed.
        entrypoint = definition.get_container_entrypoint(version) or []
        if command or defaults or entrypoint:
            seeds[(name, version)] = BackendSeed(
                run_command=command,
                parameters=list(defaults),
                entrypoint=list(entrypoint),
            )
    return seeds


async def load_scoped_backend_families(
    session: AsyncSession, models: Iterable[ModelSpecBase]
) -> Dict[Optional[int], Dict[str, BackendEnum]]:
    """Resolve each backend once per owner for a batch of deployments."""
    names_by_owner: Dict[Optional[int], set[str]] = {}
    for model in models:
        owner = getattr(model, "owner_principal_id", None)
        names_by_owner.setdefault(owner, set()).update(
            independent_engine_backends(model)
        )
    result = {}
    for owner, names in names_by_owner.items():
        families = {}
        for name in sorted(names):
            family = await resolve_backend_family_name(session, name, owner)
            if family != name:
                families[name] = BackendEnum(family)
        result[owner] = families
    return result
