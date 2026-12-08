"""CPU role images published in the Router catalog."""

import re
from collections import defaultdict
from functools import lru_cache
from importlib import resources
from typing import (
    Callable,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    TYPE_CHECKING,
)

from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.motor_artifacts import (
    EngineCoordinate,
    MotorCompatibility,
    MotorRecipeImage,
    MotorVariant,
    published_version,
)
from gpustack.schemas.pd_modes import PDPortSpec
from gpustack.utils.version import version_in_range

if TYPE_CHECKING:
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.schemas.router_source import RouterOverrideEntry

ROLE_IMAGE_SERVICES = {
    'vllm-router': {'vLLM Router'},
    'sgl-router': {'sgl-router'},
    'sglang-model-gateway': {'SGLang Model Gateway'},
    'mindie-motor': {'MindIE-Motor', 'KV Conductor'},
}
ROUTER_PROGRAMS = {
    'vLLM Router': 'vllm-router',
    'sgl-router': 'sgl-router',
    'SGLang Model Gateway': 'sglang-router',
    'MindIE-Motor': 'motor',
}
DIGEST_PATTERN = r'^sha256:[0-9a-f]{64}$'
RolePlatform = Literal['linux/amd64', 'linux/arm64']


class NoCompatibleRoleImage(ValueError):
    """The catalog has images for the program, but none match placement."""


class RoleProgram(BaseModel):
    model_config = ConfigDict(extra='forbid')

    name: Literal[
        'vLLM Router',
        'sgl-router',
        'SGLang Model Gateway',
        'MindIE-Motor',
        'KV Conductor',
    ]
    version: str
    entrypoint: List[str] = Field(min_length=1)
    health_path: Optional[str] = None
    capabilities: Optional[List[str]] = None
    cli_flags: Optional[List[str]] = None
    ports: Optional[List[PDPortSpec]] = None

    _version = field_validator('version')(published_version)

    @field_validator('entrypoint')
    @classmethod
    def validate_entrypoint(cls, args: List[str]) -> List[str]:
        if (
            not args[0]
            or args[0].startswith('-')
            or any(not arg or '\x00' in arg for arg in args)
        ):
            raise ValueError('role image requires a literal executable and arguments')
        return args

    @field_validator('health_path')
    @classmethod
    def validate_health_path(cls, path: Optional[str]) -> Optional[str]:
        if path is not None and (not path.startswith('/') or path.startswith('//')):
            raise ValueError('role image health check must be an absolute HTTP path')
        return path

    @model_validator(mode='after')
    def validate_ports(self) -> 'RoleProgram':
        names = [port.name for port in self.ports or []]
        if len(names) != len(set(names)):
            raise ValueError('program port names must be unique')
        if self.name == 'KV Conductor' and names:
            raise ValueError('KV Conductor uses a single platform-assigned port')
        return self


class RoleImageMetadata(BaseModel):
    model_config = ConfigDict(extra='forbid')

    programs: List[RoleProgram] = Field(min_length=1)
    motor: Optional[MotorVariant] = None
    compatibility: List[MotorCompatibility] = Field(default_factory=list)
    priority: int = 0

    @field_validator('compatibility', mode='before')
    @classmethod
    def normalize_compatibility(cls, compatibility):
        return [compatibility] if isinstance(compatibility, dict) else compatibility


class RoleImage(RoleImageMetadata):
    image: str
    platform: RolePlatform
    manifest_digest: Optional[str] = Field(default=None, pattern=DIGEST_PATTERN)
    index_digest: Optional[str] = Field(default=None, pattern=DIGEST_PATTERN)
    release: str
    # Withdrawn from new choices; still resolvable by an explicit version, the
    # way a deprecated engine Runner is.
    deprecated: bool = False

    _release = field_validator('release')(published_version)

    @field_validator('image')
    @classmethod
    def validate_image(cls, image: str) -> str:
        if not re.fullmatch(r'[A-Za-z0-9._:/-]+:v?[0-9][A-Za-z0-9_.-]*', image):
            raise ValueError('role image requires a versioned tag')
        return image

    @model_validator(mode='after')
    def validate_programs(self) -> 'RoleImage':
        names = {program.name for program in self.programs}
        if len(names) != len(self.programs):
            raise ValueError('duplicate program in role image')
        motor_programs = names & {'MindIE-Motor', 'KV Conductor'}
        if motor_programs and not self.motor:
            raise ValueError('Motor role images require variant data')
        if self.motor and names != motor_programs:
            raise ValueError('Motor image can only declare Motor role programs')
        return self


class RoleImageSelection(NamedTuple):
    image: RoleImage
    program: RoleProgram

    def artifact(self) -> 'PDImageArtifact':
        from gpustack.schemas.pd_mode_resolution import (
            PDBundleArtifact,
            PDImageArtifact,
        )

        bundle = ROUTER_PROGRAMS.get(self.program.name)
        executable, *args = self.program.entrypoint
        launch_mode = 'python_module' if args[:1] == ['-m'] else 'native_binary'
        if bundle in ('vllm-router', 'sgl-router') and self.program.cli_flags is None:
            launch_mode = None
        return PDImageArtifact(
            image_name=self.image.image,
            platform=self.image.platform,
            manifest_digest=self.image.manifest_digest,
            index_digest=self.image.index_digest,
            bundles=(
                [
                    PDBundleArtifact(
                        name=bundle,
                        version=self.program.version,
                        entrypoint=executable,
                        args=args,
                        launch_mode=launch_mode,
                        cli_flags=self.program.cli_flags,
                        ports=self.program.ports,
                    )
                ]
                if bundle
                else None
            ),
        )


class RoleImageCatalog(BaseModel):
    model_config = ConfigDict(extra='forbid')

    schema_version: Literal[1]
    images: List[RoleImage]

    @model_validator(mode='after')
    def unique_images(self) -> 'RoleImageCatalog':
        keys = {(image.image, image.platform) for image in self.images}
        if len(keys) != len(self.images):
            raise ValueError('duplicate role image tag and platform')
        return self

    def programs(
        self, name: str, *, include_deprecated: bool = False
    ) -> List[RoleImageSelection]:
        return [
            RoleImageSelection(image, program)
            for image in self.images
            if include_deprecated or not image.deprecated
            for program in image.programs
            if program.name == name
        ]

    def with_motor_coverage(
        self, coverage: List[MotorRecipeImage]
    ) -> 'RoleImageCatalog':
        """Apply the recipe's engine coverage to matching image variants."""
        if not coverage:
            return self
        images = []
        for image in self.images:
            rule = next(
                (
                    rule
                    for rule in coverage
                    if rule.release == image.release and rule.variant == image.motor
                ),
                None,
            )
            if rule:
                image = image.model_copy(update={'compatibility': rule.compatibility})
            images.append(image)
        return self.model_copy(update={'images': images})

    def select(
        self,
        name: str,
        *,
        version: Optional[str] = None,
        version_range: Optional[str] = None,
        version_matches: Optional[Callable[[str], bool]] = None,
        platforms: Optional[Set[str]] = None,
        engines: Optional[List[EngineCoordinate]] = None,
        preferred_platform: Optional[str] = None,
    ) -> Optional[RoleImageSelection]:
        candidates = self.programs(
            name,
            include_deprecated=version is not None,
        )
        if not candidates:
            return None
        candidates = [
            item
            for item in candidates
            if (version is None or item.program.version == version)
            and (
                not version_range
                or version_in_range(item.program.version, version_range)
            )
            and (version_matches is None or version_matches(item.program.version))
            and (platforms is None or item.image.platform in platforms)
            and (
                (not item.image.compatibility and not item.image.motor)
                or (
                    item.image.compatibility
                    and engines
                    and all(
                        any(rule.matches(engine) for rule in item.image.compatibility)
                        for engine in engines
                    )
                )
            )
        ]
        if not candidates:
            raise NoCompatibleRoleImage(f'No compatible published image for {name}.')

        newest = max(Version(item.program.version) for item in candidates)
        candidates = [
            item for item in candidates if Version(item.program.version) == newest
        ]
        newest_release = max(Version(item.image.release) for item in candidates)
        candidates = [
            item for item in candidates if Version(item.image.release) == newest_release
        ]
        priority = max(item.image.priority for item in candidates)
        candidates = [item for item in candidates if item.image.priority == priority]
        preferred = [
            item for item in candidates if item.image.platform == preferred_platform
        ]
        candidates = preferred or candidates
        artifacts = {
            (
                item.image.platform,
                item.image.image,
                tuple(item.program.entrypoint),
            )
            for item in candidates
        }
        if len(artifacts) != 1:
            raise ValueError(
                f'Multiple compatible published images for {name}. '
                'Narrow Worker placement or select a version.'
            )
        return min(candidates, key=lambda item: item.image.image)


@lru_cache(maxsize=1)
def embedded_role_images() -> Optional[RoleImageCatalog]:
    from gpustack.schemas.router_source import role_images_from_router_json

    document = resources.files('gpustack_runner').joinpath('router.py.json')
    try:
        raw = document.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    return role_images_from_router_json(raw)


async def active_role_images(
    session: AsyncSession, overrides: Optional[List['RouterOverrideEntry']] = None
) -> RoleImageCatalog:
    from gpustack.schemas.router_source import (
        RouterOverrideEntry,
        role_images_from_router_entries,
    )

    if overrides is None:
        overrides = await RouterOverrideEntry.all(session)
    remote = role_images_from_router_entries(overrides)
    if remote is not None:
        return remote
    embedded = embedded_role_images()
    if embedded is not None:
        return embedded
    return RoleImageCatalog(schema_version=1, images=[])


async def _live_pd_models(session: AsyncSession) -> list:
    from gpustack.schemas.models import Model

    return await Model.all_by_fields(
        session,
        fields={'deleted_at': None},
        extra_conditions=[Model.replicas > 0, Model.disaggregation.is_not(None)],
    )


def _pinned_programs(model) -> Set[Tuple[str, str]]:
    """The ``(program, version)`` pairs a deployment's roles pin."""
    pinned = set()
    for role in model.roles or []:
        if not role.backend_version:
            continue
        if role.name == 'router':
            if not role.backend:
                names = ROUTER_PROGRAMS
            elif role.backend == 'SGLang Router':
                names = ('sgl-router', 'SGLang Model Gateway')
            else:
                names = (role.backend,)
        else:
            continue
        pinned.update((name, role.backend_version) for name in names)
    return pinned


async def pinned_role_versions(
    session: AsyncSession,
) -> Dict[Tuple[str, str], Set[str]]:
    pinned = defaultdict(set)
    for model in await _live_pd_models(session):
        for coordinate in _pinned_programs(model):
            pinned[coordinate].add(model.name)
    return dict(pinned)


async def _saved_plan_role_images(
    session: AsyncSession, models: list
) -> Dict[int, Set[Tuple[str, str]]]:
    """The ``(image_name, platform)`` targets each deployment's live saved plans bind.

    Covers the revisions the deployment's controllers reference and those its
    live instances run. A deployment is left out, meaning unknown, when it has no
    revision state or one of those revisions has no readable plan.
    """
    from sqlmodel import select

    from gpustack.schemas.model_revisions import ModelRevision
    from gpustack.schemas.models import ModelInstance

    revisions: Dict[int, Set[int]] = {}
    for model in models:
        state = getattr(model, 'pd_revision_state', None)
        if state is None:
            continue
        revisions[model.id] = {
            revision
            for revision in (
                state.running_revision_id,
                state.target_revision_id,
                state.last_successful_revision_id,
            )
            if revision is not None
        }
    if not revisions:
        return {}
    for model_id, revision in (
        await session.exec(
            select(ModelInstance.model_id, ModelInstance.pd_revision_id).where(
                ModelInstance.model_id.in_(list(revisions)),
                ModelInstance.deleted_at.is_(None),
                ModelInstance.pd_revision_id.is_not(None),
            )
        )
    ).all():
        revisions[model_id].add(revision)
    wanted = set().union(*revisions.values())
    plans = (
        dict(
            (
                await session.exec(
                    select(ModelRevision.id, ModelRevision.plan).where(
                        ModelRevision.id.in_(list(wanted))
                    )
                )
            ).all()
        )
        if wanted
        else {}
    )
    result: Dict[int, Set[Tuple[str, str]]] = {}
    for model_id, revision_ids in revisions.items():
        targets: Set[Tuple[str, str]] = set()
        for revision in revision_ids:
            roles = (plans.get(revision) or {}).get('roles')
            if not isinstance(roles, dict):
                break
            for role in roles.values():
                if not isinstance(role, dict):
                    continue
                artifact = role.get('artifact') or {}
                image_name = artifact.get('image_name') or role.get('image_name')
                platform = artifact.get('platform')
                if image_name and platform:
                    targets.add((image_name, platform))
        else:
            if revision_ids:
                result[model_id] = targets
    return result


async def _role_image_users(
    session: AsyncSession,
) -> Callable[['RoleImage'], Set[str]]:
    """Names of live PD deployments that depend on a catalog image.

    A deployment with readable saved plans depends on the ``(image, platform)``
    targets those plans bind, whether its Router or KV Conductor roles are
    explicitly pinned or Auto. Without readable saved plans, a deployment falls
    back to its pinned program versions.
    """
    live = await _live_pd_models(session)
    saved_images = await _saved_plan_role_images(session, live)
    entries = [(model, _pinned_programs(model)) for model in live]

    def users(image: RoleImage) -> Set[str]:
        programs = {(program.name, program.version) for program in image.programs}
        matched: Set[str] = set()
        for model, pinned in entries:
            model_id = getattr(model, 'id', None)
            if model_id in saved_images:
                if (image.image, image.platform) in saved_images[model_id]:
                    matched.add(model.name)
            elif programs & pinned:
                matched.add(model.name)
        return matched

    return users


async def role_images_in_use(
    session: AsyncSession,
) -> Callable[['RoleImage'], bool]:
    """Whether a live deployment depends on a catalog image.

    Any live PD deployment with readable saved plans protects the image targets
    its plans bind (including Auto/unpinned Router and KV Conductor roles);
    others fall back to pinned program versions.
    """
    users = await _role_image_users(session)
    return lambda image: bool(users(image))


async def reject_removing_live_role_versions(
    session: AsyncSession,
    previous: Optional[RoleImageCatalog],
    proposed: Optional[RoleImageCatalog],
) -> None:
    def catalog_images(catalog: Optional[RoleImageCatalog]) -> List[RoleImage]:
        if catalog is None:
            catalog = embedded_role_images()
        return list(catalog.images) if catalog is not None else []

    proposed_by_target: Dict[Tuple[str, str], Set[Tuple[str, str]]] = defaultdict(set)
    for image in catalog_images(proposed):
        proposed_by_target[(image.image, image.platform)].update(
            (program.name, program.version) for program in image.programs
        )

    removed = [
        image
        for image in catalog_images(previous)
        if not {(program.name, program.version) for program in image.programs}.issubset(
            proposed_by_target.get((image.image, image.platform), set())
        )
    ]
    if not removed:
        return
    users = await _role_image_users(session)
    in_use: Set[str] = set()
    for image in removed:
        in_use.update(users(image))
    if in_use:
        models = ', '.join(sorted(in_use))
        raise ValueError(f'The role catalog would remove a version in use by {models}.')
