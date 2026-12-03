"""Resolve Router backend definitions and command ownership."""

import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.inference_backend import InferenceBackend, is_sglang_router_family
from gpustack.schemas.models import BackendEnum, RoleSpec, find_role, role_backend_field
from gpustack.schemas.pd_modes import PDRouterProtocolEnum
from gpustack.utils.inference_backend import merge_backend_definitions

NATIVE_VLLM_ROUTER_REPOSITORY = "vllm/vllm-router"
LEGACY_NATIVE_VLLM_ROUTER_VERSION = "0.1.17"
NATIVE_VLLM_ROUTER_VERSION = "0.1.18"
LEGACY_NATIVE_VLLM_ROUTER_IMAGE = (
    f"{NATIVE_VLLM_ROUTER_REPOSITORY}:v{LEGACY_NATIVE_VLLM_ROUTER_VERSION}"
)
NATIVE_VLLM_ROUTER_IMAGE = (
    f"{NATIVE_VLLM_ROUTER_REPOSITORY}:v{NATIVE_VLLM_ROUTER_VERSION}"
)
NATIVE_VLLM_ROUTER_AMD64_IMAGE = f"{NATIVE_VLLM_ROUTER_IMAGE}-x86_64"

LEGACY_NATIVE_VLLM_ROUTER_INDEX = (
    "sha256:1128e09f5dc92b201753bc2f306488942d608ec747410f6c207354f0bf377c42"
)
LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS = {
    "linux/amd64": "sha256:cee5be1e3befa8784aa38ad1dfdfce5c121a9d067026d441988e25415404ba2e",
    "linux/arm64": "sha256:9bb911e0dcd2d86352537bc79873b0845411c73c37118063a636e73c8b6e149b",
}
NATIVE_VLLM_ROUTER_AMD64_MANIFEST = (
    'sha256:725021f8fa5d1db75996d81288f8da39600c0eb56bb8a1c6894ebea02d26e67e'
)


def native_vllm_router_image_version(image: str) -> Optional[str]:
    """Identify the upstream native Router image versions with a known CLI."""
    reference = image.removeprefix('docker.io/')
    if reference in (
        NATIVE_VLLM_ROUTER_IMAGE,
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
        f'{NATIVE_VLLM_ROUTER_REPOSITORY}@{NATIVE_VLLM_ROUTER_AMD64_MANIFEST}',
    ):
        return NATIVE_VLLM_ROUTER_VERSION
    repository, _, digest = reference.partition('@')
    if reference == LEGACY_NATIVE_VLLM_ROUTER_IMAGE or (
        repository == NATIVE_VLLM_ROUTER_REPOSITORY
        and digest
        in (
            LEGACY_NATIVE_VLLM_ROUTER_INDEX,
            *LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS.values(),
        )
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


def resolve_router_launch(
    model, backend: Optional[InferenceBackend] = None
) -> RouterLaunch:
    """Role command > selected version > selected backend default > recipe.

    Only an explicitly selected Router backend contributes a command. A parent
    backend supplies image/version defaults, never its engine invocation.
    Backend commands retain their entrypoint/args contract; role commands are
    complete invocations and replace that contract.
    """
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
    if backend is not None and getattr(role, 'backend', None) == backend.backend_name:
        version = role_backend_field(role, 'backend_version', None)
        launch.version = backend.resolve_target_version(version) or version
        config = backend.version_configs.root.get(launch.version)
        launch.env = backend.get_backend_env(launch.version)
        version_command = config.run_command if config else None
        if version_command and version_command.strip():
            launch.source, launch.command = 'backend_version', version_command
        elif backend.default_run_command and backend.default_run_command.strip():
            launch.source, launch.command = (
                'backend_default',
                backend.default_run_command,
            )
        if launch.command:
            launch.entrypoint = backend.get_container_entrypoint(launch.version)
            if launch.version is None and backend.default_entrypoint:
                launch.entrypoint = shlex.split(backend.default_entrypoint)
    command = getattr(role, 'run_command', None)
    if command and command.strip():
        launch.source, launch.command, launch.entrypoint = 'role', command, None
    return launch


async def router_backend_definition(
    session: AsyncSession, model, *, cached: bool = False
) -> Optional[InferenceBackend]:
    """Load the Router's selected backend within the deployment owner's scope.

    Reconciliation uses the existing backend catalog cache, invalidated by
    backend writes and synchronized across servers. Admission reads its current
    session so an uncommitted definition can never be replaced by a cache entry.
    """
    role = find_role(model, 'router')
    if (
        role is None
        or not getattr(role, 'backend', None)
        or role.backend == BackendEnum.CUSTOM
        or is_sglang_router_family(role.backend)
        or is_native_vllm_router_selection(role)
    ):
        return None
    owner_id = getattr(model, 'owner_principal_id', None)
    if cached:
        scopes = {
            backend.owner_principal_id: backend
            for backend in await InferenceBackend.cached_all()
            if backend.backend_name == role.backend
            and backend.owner_principal_id in (None, owner_id)
        }
        platform = scopes.get(None)
        owner = scopes.get(owner_id) if owner_id is not None else None
    else:
        platform = await InferenceBackend.one_by_fields(
            session, {'backend_name': role.backend, 'owner_principal_id': None}
        )
        owner = (
            await InferenceBackend.one_by_fields(
                session, {'backend_name': role.backend, 'owner_principal_id': owner_id}
            )
            if owner_id is not None
            else None
        )
    return merge_backend_definitions(platform, owner)
