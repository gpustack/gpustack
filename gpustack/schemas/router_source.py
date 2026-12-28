import json
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Type, get_args

from pydantic import BaseModel, Field
from sqlalchemy import Column, Text
from sqlmodel import Field as SQLField, SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins import BaseModelMixin
from .common import NullToEmptyString, pydantic_column_type
from .role_images import (
    ROLE_IMAGE_SERVICES,
    RoleImage,
    RoleImageCatalog,
    RoleImageMetadata,
    RoleProgram,
    role_images_in_use,
)
from .source import SourceContent, SourceMixin, SourceTypeEnum

logger = logging.getLogger(__name__)

# Natural key across router catalog documents; two rows sharing it describe the
# same slot, later source wins.
_KEY_FIELDS: Tuple[str, ...] = (
    "service",
    "service_version",
    "variant",
    "platform",
)

# All router catalog entry fields in a stable order for canonical JSON.
_ROUTER_FIELDS: Tuple[str, ...] = (
    "service",
    "service_version",
    "variant",
    "platform",
    "docker_image",
    "deprecated",
)

_ARTIFACT_FIELDS = {
    "image_manifest_digest": "manifest_digest",
    "image_index_digest": "index_digest",
    "role_image": "role_image",
}

_REQUIRED_ENTRY_FIELDS: Tuple[str, ...] = (
    "service",
    "service_version",
    "platform",
    "docker_image",
)

_OFFICIAL_CPU_ROUTERS = {
    "vllm-router": (
        ("gpustack/mirrored-vllm-router", "vllm/vllm-router"),
        "vLLM Router",
    ),
    "sgl-router": (
        ("gpustack/mirrored-sgl-router", "lmsysorg/sgl-router"),
        "sgl-router",
    ),
}

# The admin's row of the router source table. Router has no BUILTIN row (its
# baseline is the packaged ``gpustack_runner/router.py.json`` catalog); OFFICIAL
# uses the shared ``OFFICIAL_SOURCE_NAME``.
CUSTOM_ROUTER_SOURCE_NAME = "custom"


class RouterArtifact(BaseModel):
    manifest_digest: Optional[str] = Field(default=None, max_length=71)
    index_digest: Optional[str] = Field(default=None, max_length=71)
    role_image: Optional[RoleImageMetadata] = None


class RouterOverrideEntryBase(SQLModel):
    """The fields shared by stored router override entries."""

    service: str = SQLField(index=True)
    service_version: str = SQLField(default="")
    variant: str = SQLField(
        default="", sa_column=Column(NullToEmptyString(), nullable=True)
    )
    platform: str = SQLField(default="")
    docker_image: str = SQLField(sa_column=Column(Text, nullable=False))
    deprecated: bool = SQLField(default=False)

    # Which source produced this row (last writer wins a key).
    source_name: str = SQLField(default="")
    source_type: SourceTypeEnum = SQLField(default=SourceTypeEnum.BUILTIN)
    # Reserved for future multi-tenancy; excluded from serialized responses.
    owner_principal_id: Optional[int] = SQLField(default=None, exclude=True)


class RouterOverrideEntry(RouterOverrideEntryBase, BaseModelMixin, table=True):
    __tablename__ = "router_override_entries"
    id: Optional[int] = SQLField(default=None, primary_key=True)
    artifact: Optional[RouterArtifact] = SQLField(
        sa_column=Column(pydantic_column_type(RouterArtifact, exclude_none=True)()),
        default=None,
    )


class RouterImageSource(SourceMixin, BaseModelMixin, table=True):
    """A source of standalone PD router image overrides; the leader reconciles
    all enabled rows into ``RouterOverrideEntry``. URL fetches a JSON array
    validated by ``normalize_router_json``.
    """

    __tablename__ = "router_image_sources"
    id: Optional[int] = SQLField(default=None, primary_key=True)


def _router_key(obj) -> Tuple:
    """Natural key for a ``RouterOverrideEntry``."""
    return tuple(getattr(obj, field) for field in _KEY_FIELDS)


def _nested_model(annotation: Any) -> Optional[Type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        nested = _nested_model(arg)
        if nested is not None:
            return nested
    return None


def _known_keys(model: Type[BaseModel], value: Any, path: str, dropped: Set[str]):
    if not isinstance(value, dict):
        return value
    known = {}
    for key, item in value.items():
        field = model.model_fields.get(key)
        if field is None:
            dropped.add(f"{path}.{key}")
            continue
        nested = _nested_model(field.annotation)
        if nested is not None and isinstance(item, list):
            item = [
                _known_keys(nested, part, f"{path}.{key}", dropped) for part in item
            ]
        elif nested is not None:
            item = _known_keys(nested, item, f"{path}.{key}", dropped)
        known[key] = item
    return known


def _readable_role_metadata(value: Dict, service: Any, dropped: Set[str]) -> Dict:
    """``role_image`` reduced to what this version reads: unknown keys at any
    depth, and programs the service does not carry here, go with a warning, so a
    newer catalog still yields the images this version can launch."""
    known = _known_keys(RoleImageMetadata, value, "role_image", dropped)
    programs = known.get("programs")
    if isinstance(programs, list):
        names = ROLE_IMAGE_SERVICES.get(str(service), set())
        readable = [
            program
            for program in programs
            if not isinstance(program, dict) or program.get("name") in names
        ]
        if len(readable) != len(programs):
            dropped.add(f"role_image.programs of {service}")
        known["programs"] = readable
    return known


def _skip_router_row(index: int, item: Any, exc: Exception) -> None:
    service = getattr(item, "service", None) or (
        item.get("service") if isinstance(item, dict) else None
    )
    image = getattr(item, "docker_image", None) or (
        item.get("docker_image") if isinstance(item, dict) else None
    )
    logger.warning(
        f"Skipping Router image entry #{index} ({service} {image}) this "
        f"version cannot read: {exc}"
    )


def _entry_from_dict(value: Dict) -> RouterOverrideEntry:
    entry = RouterOverrideEntry.model_validate(value)
    fields = {
        stored: value[wire]
        for wire, stored in _ARTIFACT_FIELDS.items()
        if value.get(wire) is not None
    }
    if fields:
        entry.artifact = RouterArtifact.model_validate(fields)
    return entry


def _flatten_artifact(entry: RouterOverrideEntry) -> Dict:
    """Reconstruct wire artifact fields from a stored router artifact."""
    if entry.artifact is None:
        return {}
    fields: Dict[str, Any] = {
        wire: value
        for wire, stored in _ARTIFACT_FIELDS.items()
        if (value := getattr(entry.artifact, stored)) is not None
    }
    if entry.artifact.role_image is not None:
        fields["role_image"] = entry.artifact.role_image.model_dump(
            mode="json", exclude_none=True
        )
    return fields


def _entry_to_dict(entry: RouterOverrideEntry) -> Dict:
    """Canonical dict form of a router override row."""
    fields = {field: getattr(entry, field) for field in _ROUTER_FIELDS}
    fields.update(_flatten_artifact(entry))
    return fields


def _is_official_reference(image: str, reference: str) -> bool:
    """``reference`` on Docker Hub or under a registry mirror's host."""
    image = image.removeprefix("docker.io/")
    if image == reference:
        return True
    host, _, path = image.partition("/")
    return path == reference and ("." in host or ":" in host or host == "localhost")


def _role_image(entry: RouterOverrideEntry) -> RoleImage:
    if entry.service not in ROLE_IMAGE_SERVICES:
        raise ValueError(f"unknown router service {entry.service}")
    artifact = entry.artifact
    metadata = artifact.role_image if artifact else None
    if metadata is None:
        official = _OFFICIAL_CPU_ROUTERS.get(entry.service)
        if official is None:
            raise ValueError(f"router service {entry.service} requires role_image")
        repositories, name = official
        version = entry.service_version
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) or not any(
            _is_official_reference(entry.docker_image, f"{repo}:v{version}")
            for repo in repositories
        ):
            raise ValueError(
                "Nonstandard Router repositories and tags require role_image"
            )
        metadata = RoleImageMetadata(
            programs=[
                RoleProgram(
                    name=name,
                    version=version,
                    entrypoint=[f"/usr/local/bin/{entry.service}"],
                ),
            ],
        )
    if any(
        program.name not in ROLE_IMAGE_SERVICES[entry.service]
        for program in metadata.programs
    ):
        raise ValueError(f"role_image programs must belong to {entry.service}")
    return RoleImage(
        **metadata.model_dump(),
        image=entry.docker_image,
        platform=entry.platform,
        manifest_digest=artifact.manifest_digest if artifact else None,
        index_digest=artifact.index_digest if artifact else None,
        release=entry.service_version,
        deprecated=entry.deprecated,
    )


def _stored_role_image(entry: RouterOverrideEntry) -> Optional[RoleImage]:
    try:
        return _role_image(entry)
    except ValueError:
        logger.warning("Skipping an invalid stored router image for %s", entry.service)
        return None


def _extract_known_fields(
    item: Dict[str, Any],
    known_fields: Set[str],
    unknown_fields: Set[str],
    strict: bool,
) -> Dict[str, Any]:
    legacy_variant = "variant" not in item and "backend_variant" in item
    ignored_legacy = {"backend_variant"} if legacy_variant else set()
    unknown_fields.update(
        str(key)
        for key in item
        if key not in known_fields and key not in ignored_legacy
    )
    known = {key: value for key, value in item.items() if key in known_fields}
    if legacy_variant:
        known["variant"] = item["backend_variant"] or ""
    elif known.get("variant") is None:
        known["variant"] = ""
    if known.get("deprecated") is None:
        known["deprecated"] = False
    if not strict and isinstance(known.get("role_image"), dict):
        known["role_image"] = _readable_role_metadata(
            known["role_image"], item.get("service"), unknown_fields
        )
    return known


def _decode_router_rows(
    raw: Optional[str], strict: bool = False
) -> List[RouterOverrideEntry]:
    """Parse and validate router JSON rows, returning unsaved
    ``RouterOverrideEntry`` objects.

    In non-strict mode (OTA/URL), unknown keys are stripped with a warning and
    individual unreadable rows (e.g. future services or malformed metadata) are
    skipped rather than rejecting the entire document.
    """
    try:
        raw_entries = json.loads(raw or "")
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"content is not valid JSON: {e}")
    if not isinstance(raw_entries, list):
        raise ValueError("content must be a JSON array of router entries")

    known_fields = set(_ROUTER_FIELDS) | set(_ARTIFACT_FIELDS)
    unknown_fields: Set[str] = set()
    entries: List[RouterOverrideEntry] = []
    for index, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"entry #{index} must be a JSON object")
        known = _extract_known_fields(item, known_fields, unknown_fields, strict)
        missing = [key for key in _REQUIRED_ENTRY_FIELDS if not item.get(key)]
        try:
            if missing:
                raise ValueError(
                    f"entry #{index} is missing required field(s): "
                    f"{', '.join(missing)}"
                )
            entries.append(_entry_from_dict(known))
        except ValueError as exc:
            if strict:
                if missing:
                    raise
                raise ValueError(f"entry #{index} is invalid: {exc}") from exc
            _skip_router_row(index, item, exc)
    if unknown_fields:
        listed = ", ".join(sorted(unknown_fields))
        if strict:
            raise ValueError(f"unknown router field(s): {listed}")
        logger.warning(
            f"Ignoring router field(s) this version does not know: {listed}. "
            f"The document was published for a newer GPUStack."
        )
    return entries


def _router_rows(
    entries: List[RouterOverrideEntry], strict: bool
) -> List[Tuple[RouterOverrideEntry, RoleImage]]:
    """Pair each valid router entry with its resolved ``RoleImage``.

    An entry that does not resolve to a usable image, or collides with an
    earlier coordinate or ``(image, platform)`` target, raises ``ValueError``
    when ``strict``; otherwise it is skipped with a warning.
    """
    keys: Set[Tuple] = set()
    targets: Set[Tuple[str, str]] = set()
    rows: List[Tuple[RouterOverrideEntry, RoleImage]] = []
    for index, entry in enumerate(entries):
        try:
            image = _role_image(entry)
            key = _router_key(entry)
            if key in keys:
                raise ValueError("duplicate Router coordinate")
            if (image.image, image.platform) in targets:
                raise ValueError("duplicate role image tag and platform")
            keys.add(key)
            targets.add((image.image, image.platform))
        except ValueError as exc:
            if strict:
                raise ValueError(f"entry #{index} is invalid: {exc}") from exc
            _skip_router_row(index, entry, exc)
            continue
        rows.append((entry, image))
    return rows


def _parse_router_json(
    raw: Optional[str], strict: bool = False
) -> List[RouterOverrideEntry]:
    """Decode and validate a router catalog document."""
    entries = _decode_router_rows(raw, strict)
    return [entry for entry, _ in _router_rows(entries, strict)]


def normalize_router_json(raw: Optional[str], strict: bool = False) -> str:
    """Validate raw router JSON and return canonical text stored in a source's
    ``content``. Raises ``ValueError`` on malformed or empty input.
    """
    entries = _parse_router_json(raw, strict)
    if not entries:
        raise ValueError("An active Router source cannot publish an empty catalog")
    return json.dumps(
        [_entry_to_dict(entry) for entry in entries], ensure_ascii=False, sort_keys=True
    )


def role_images_from_router_entries(
    entries: List[RouterOverrideEntry],
    *,
    validate: bool = False,
) -> Optional[RoleImageCatalog]:
    """Read typed standalone role images from router override entries.

    Returns ``None`` when no usable role images exist, allowing callers to fall
    back to the next catalog tier (embedded ``router.py.json`` -> ``pd-modes.yaml``).
    """
    images = [image for _, image in _router_rows(entries, validate)]
    if images:
        return RoleImageCatalog(schema_version=1, images=images)
    return None


def role_images_from_router_json(
    raw: Optional[str],
    *,
    strict: bool = False,
) -> Optional[RoleImageCatalog]:
    if not raw:
        return None
    return role_images_from_router_entries(
        _decode_router_rows(raw, strict=strict), validate=strict
    )


def router_entries_from_sources(
    sources: List[SourceContent],
) -> List[RouterOverrideEntry]:
    """Parse, stamp, and merge ordered router sources by natural key
    ``(service, service_version, variant, platform)`` (later source wins).

    Also enforces unique ``(docker_image, platform)`` targets across keys so a
    later source republishing the same image under a new variant supersedes the
    earlier row cleanly.
    """
    merged: Dict[Tuple, RouterOverrideEntry] = {}
    role_keys: Dict[Tuple[str, str], Tuple] = {}
    role_targets_by_key: Dict[Tuple, Tuple[str, str]] = {}
    skipped: List[str] = []
    for source in sources:
        try:
            entries = _parse_router_json(source.content)
        except ValueError as e:
            logger.error(f"Skipping unreadable router source {source.name}: {e}")
            skipped.append(source.name)
            continue
        for entry in entries:
            entry.source_name = source.name
            entry.source_type = source.source_type
            key = _router_key(entry)
            if old_target := role_targets_by_key.pop(key, None):
                if role_keys.get(old_target) == key:
                    del role_keys[old_target]
            image = _stored_role_image(entry)
            if image is not None:
                target = (image.image, image.platform)
                previous_key = role_keys.get(target)
                if previous_key is not None and previous_key != key:
                    merged.pop(previous_key, None)
                    role_targets_by_key.pop(previous_key, None)
                role_keys[target] = key
                role_targets_by_key[key] = target
            merged[key] = entry
    if skipped and len(skipped) == len(sources):
        raise ValueError(f"no router source could be read: {', '.join(skipped)}")
    return list(merged.values())


async def _role_survivors(
    session: AsyncSession,
    existing_rows: List[RouterOverrideEntry],
    entries: List[RouterOverrideEntry],
) -> Set[Tuple]:
    """Keys of stored router rows a live deployment still uses, which the
    incoming rows withdraw. A row the incoming document also publishes under
    another key (same tag and platform) is superseded rather than kept.
    """
    if not entries:
        return set()
    updated_keys = {_router_key(entry) for entry in entries}
    incoming = {
        (image.image, image.platform)
        for _, image in _router_rows(entries, strict=False)
    }
    withdrawn = {
        _router_key(entry): image
        for entry in existing_rows
        if _router_key(entry) not in updated_keys
        and (image := _stored_role_image(entry)) is not None
        and (image.image, image.platform) not in incoming
    }
    if not withdrawn:
        return set()
    in_use = await role_images_in_use(session)
    survivors = {key for key, image in withdrawn.items() if in_use(image)}
    for key in sorted(survivors):
        image = withdrawn[key]
        logger.warning(
            f"Router source no longer carries role image {image.image} "
            f"({image.platform}), kept because a live deployment uses it."
        )
    return survivors


async def reconcile_router_overrides(
    session: AsyncSession, sources: List[SourceContent]
) -> None:
    """Rewrite ``RouterOverrideEntry`` from the ordered sources atomically.

    Empty input clears the override table so the cluster falls back to the
    embedded ``gpustack_runner/router.py.json`` catalog. Live router images
    withdrawn by a non-empty incoming update survive until no live deployment
    depends on them.
    """
    entries = router_entries_from_sources(sources)
    existing_rows = await RouterOverrideEntry.all(session)
    role_survivors = await _role_survivors(session, existing_rows, entries)
    for existing in existing_rows:
        if _router_key(existing) in role_survivors:
            continue
        await existing.delete(session, auto_commit=False)
    for entry in entries:
        await RouterOverrideEntry.create(session, entry, auto_commit=False)
    await session.commit()
