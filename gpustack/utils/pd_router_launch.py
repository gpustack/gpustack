"""Resolve Router command ownership and standalone image helpers."""

import re
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from gpustack.schemas.models import RoleSpec, find_role
from gpustack.schemas.pd_modes import PDRouterProtocolEnum

MODEL_PATH_PLACEHOLDER = "{{model_path}}"

NATIVE_VLLM_ROUTER_REPOSITORY = "gpustack/mirrored-vllm-router"
UPSTREAM_NATIVE_VLLM_ROUTER_REPOSITORY = "vllm/vllm-router"
NATIVE_VLLM_ROUTER_REPOSITORIES = (
    NATIVE_VLLM_ROUTER_REPOSITORY,
    UPSTREAM_NATIVE_VLLM_ROUTER_REPOSITORY,
)
LEGACY_NATIVE_VLLM_ROUTER_VERSION = "0.1.17"
NATIVE_VLLM_ROUTER_VERSION = "0.1.18"
LEGACY_NATIVE_VLLM_ROUTER_IMAGE = (
    f"{NATIVE_VLLM_ROUTER_REPOSITORY}:v{LEGACY_NATIVE_VLLM_ROUTER_VERSION}"
)
NATIVE_VLLM_ROUTER_IMAGE = (
    f"{NATIVE_VLLM_ROUTER_REPOSITORY}:v{NATIVE_VLLM_ROUTER_VERSION}"
)
NATIVE_VLLM_ROUTER_AMD64_IMAGE = f"{NATIVE_VLLM_ROUTER_IMAGE}-x86_64"
UPSTREAM_LEGACY_NATIVE_VLLM_ROUTER_IMAGE = (
    f"{UPSTREAM_NATIVE_VLLM_ROUTER_REPOSITORY}:v{LEGACY_NATIVE_VLLM_ROUTER_VERSION}"
)
UPSTREAM_NATIVE_VLLM_ROUTER_IMAGE = (
    f"{UPSTREAM_NATIVE_VLLM_ROUTER_REPOSITORY}:v{NATIVE_VLLM_ROUTER_VERSION}"
)
UPSTREAM_NATIVE_VLLM_ROUTER_AMD64_IMAGE = f"{UPSTREAM_NATIVE_VLLM_ROUTER_IMAGE}-x86_64"


def has_explicit_pull_reference(image: Optional[str]) -> bool:
    """Check for an image reference with an explicit tag or digest."""
    if not image or re.search(r"\s", image):
        return False
    repository, separator, digest = image.partition("@")
    if separator:
        return bool(repository and re.fullmatch(r"sha256:[0-9a-f]{64}", digest))
    name, _, tag = image.rsplit("/", 1)[-1].partition(":")
    return bool(name and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag))


def native_vllm_router_image_version(image: str) -> Optional[str]:
    """Identify the official native Router image versions with a known CLI."""
    reference = image.removeprefix('docker.io/')
    if reference in (
        NATIVE_VLLM_ROUTER_IMAGE,
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
        UPSTREAM_NATIVE_VLLM_ROUTER_IMAGE,
        UPSTREAM_NATIVE_VLLM_ROUTER_AMD64_IMAGE,
    ):
        return NATIVE_VLLM_ROUTER_VERSION
    if reference in (
        LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
        UPSTREAM_LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
    ):
        return LEGACY_NATIVE_VLLM_ROUTER_VERSION
    return None


def is_native_vllm_router_selection(role: Optional[RoleSpec]) -> bool:
    return bool(
        role
        and role.name == 'router'
        and role.backend == 'vLLM Router'
        and role.image_name
        and native_vllm_router_image_version(role.image_name)
    )


_ISOLATED_CATALOG_ROUTER_BACKENDS = frozenset(
    {'sgl-router', 'vLLM Router', 'SGLang Model Gateway'}
)


def is_isolated_router_executable(executable, router) -> bool:
    """Return True when a resolved Router executable runs in an isolated catalog container."""
    if executable is None or router is None:
        return False
    image_source = (
        executable.get("image_source")
        if isinstance(executable, dict)
        else getattr(executable, "image_source", None)
    )
    backend = (
        executable.get("backend")
        if isinstance(executable, dict)
        else getattr(executable, "backend", None)
    )
    adapter = (
        router.get("adapter")
        if isinstance(router, dict)
        else getattr(router, "adapter", None)
    )
    protocol = (
        router.get("protocol")
        if isinstance(router, dict)
        else getattr(router, "protocol", None)
    )
    protocol_val = protocol.value if hasattr(protocol, "value") else protocol
    return bool(
        image_source == "role_catalog"
        and backend in _ISOLATED_CATALOG_ROUTER_BACKENDS
        and adapter != "motor_v1"
        and protocol_val != PDRouterProtocolEnum.USER_PROVIDED.value
    )


def is_isolated_catalog_router(model, role_name: Optional[str]) -> bool:
    """Match non-Motor standalone CPU Routers selected by the frozen role catalog."""
    if role_name != 'router':
        return False
    executable = getattr(model, '_frozen_pd_router', None)
    mode = getattr(model, '_frozen_pd_mode', None)
    router = mode.router if mode else None
    return is_isolated_router_executable(executable, router)


def _router_launch_reads_model_path(model, role_name: str) -> bool:
    """Whether the effective frozen Router launch references `{{model_path}}`.

    Recipe arguments whose flag the role overrides or suppresses are dropped,
    exactly as the Worker renders them, so an override such as a Hub tokenizer
    ID does not keep the recipe's tokenizer path alive.
    """
    from gpustack.validation.pd.effective import (
        argument_groups,
        suppressed_parameters,
    )

    executable = model._frozen_pd_router
    router = model._frozen_pd_mode.router
    # The frozen executable stores argv. A flag inside a value is not an override.
    overrides = getattr(executable, 'backend_parameters', None) or []
    role = find_role(model, role_name) if hasattr(model, 'roles') else None
    replaced = suppressed_parameters(role) | {
        flag for flag, _ in argument_groups(overrides, tokenized=True) if flag
    }
    raw_recipe = (
        getattr(router, 'command', None)
        or getattr(executable, 'required_args', None)
        or []
    )
    recipe = [
        token
        for flag, tokens in argument_groups(raw_recipe, tokenized=True)
        if flag not in replaced
        for token in tokens
    ]
    values = [
        *recipe,
        *overrides,
        getattr(executable, 'run_command', None) or '',
        *(getattr(router, 'env', None) or {}).values(),
        *(getattr(executable, 'env', None) or {}).values(),
    ]
    return any(MODEL_PATH_PLACEHOLDER in value for value in values)


def standalone_router_model_files(
    model, role_name: Optional[str]
) -> Optional[Literal['none', 'tokenizer']]:
    """Select the model files an isolated catalog CPU Router can read.

    Returns:
        None when the role keeps the engine model acquisition (any non-Router
        role, an engine-image Router, or a Router the user brings). Otherwise
        'tokenizer' when the Router reads the bounded tokenizer whitelist, or
        'none' when it reads no model file at all.

    A catalog Router image reads model files only through `{{model_path}}`
    in its launch; without one it needs none. The isolated Router sees
    `{{model_path}}` as the read-only tokenizer directory. MindIE-Motor
    reads the tokenizer only for KV affinity, which is exactly when the plan
    carries a KV Conductor.
    """
    if role_name != 'router':
        return None
    executable = getattr(model, '_frozen_pd_router', None)
    mode = getattr(model, '_frozen_pd_mode', None)
    router = mode.router if mode else None
    if executable is None or router is None:
        return None
    if getattr(router, 'adapter', None) == 'motor_v1':
        from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE

        return 'tokenizer' if find_role(model, KV_CONDUCTOR_ROLE) else 'none'
    if (
        getattr(executable, 'image_source', None) != 'role_catalog'
        or getattr(router, 'protocol', None) == PDRouterProtocolEnum.USER_PROVIDED
    ):
        return None
    return 'tokenizer' if _router_launch_reads_model_path(model, role_name) else 'none'


@dataclass
class RouterLaunch:
    source: str = 'recipe'
    command: Optional[str] = None
    entrypoint: Optional[List[str]] = None
    version: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)

    @property
    def uses_backend_command(self) -> bool:
        return self.source in ('backend_version', 'backend_default')


def resolve_router_launch(model) -> RouterLaunch:
    """Resolve Router launch settings from a bound plan or role command."""
    role = find_role(model, 'router')
    launch = RouterLaunch()
    if role is None:
        return launch
    frozen = getattr(model, "_frozen_pd_router", None)
    if frozen is not None:
        mode = model._frozen_pd_mode
        if mode.router.protocol != PDRouterProtocolEnum.USER_PROVIDED:
            return RouterLaunch(version=frozen.backend_version)
        if not frozen.run_command:
            return RouterLaunch(
                source="role",
                command=shlex.join(frozen.entrypoint or []),
                version=frozen.backend_version,
                env=frozen.env,
            )
        return RouterLaunch(
            source=frozen.command_source,
            command=frozen.run_command,
            entrypoint=frozen.entrypoint,
            version=frozen.backend_version,
            env=frozen.env,
        )
    command = getattr(role, 'run_command', None)
    if command and command.strip():
        launch.source, launch.command, launch.entrypoint = 'role', command, None
    return launch
