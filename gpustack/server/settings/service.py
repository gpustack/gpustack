"""Platform settings. Only trusted consumers use read_online."""

from typing import Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ClientFacingValidationError,
    ConflictException,
    InvalidException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.config.config import Config
from gpustack.schemas.system_settings import (
    SettingPublic,
    SettingTestResult,
    SettingUpdate,
    SystemSetting,
)
from gpustack.server.settings import SettingSpec, registered_groups
from gpustack.server.settings.storage import (
    STALE,
    key_ready,
    load_row,
    lock_revision,
    read_values,
    save_values,
    suspend_rows,
    validate_values,
)
from gpustack.utils.envs import get_gpustack_env_bool

__all__ = [
    "get_setting",
    "lock_revision",
    "read_online",
    "suspend_deployment_settings",
    "test_setting",
    "update_setting",
]


def _spec(key: str) -> SettingSpec:
    spec = registered_groups().get(key)
    if spec is None:
        raise NotFoundException("Unknown settings group")
    return spec


def _locked_by(cfg: Config, spec: SettingSpec) -> list[str]:
    fields = [name for name in spec.deployment_fields if name in cfg._deployment_fields]
    if fields and spec.internal_default and spec.internal_default(cfg):
        return []
    return fields


def _deployment_managed(cfg: Config, spec: SettingSpec) -> bool:
    return bool(_locked_by(cfg, spec))


def _read_only() -> bool:
    # Operators freeze writes on all replicas during a rolling upgrade.
    # Same-version replicas arbitrate concurrent edits in the database.
    return bool(get_gpustack_env_bool("SYSTEM_SETTINGS_READ_ONLY"))


async def suspend_deployment_settings(session: AsyncSession, cfg: Config) -> None:
    """Call after migration, before the server starts serving requests."""
    from gpustack.server.settings.authentication import (
        deployment_binding,
        deployment_binding_conflicts,
    )

    managed = {
        spec.key: fields
        for spec in registered_groups().values()
        if (fields := _locked_by(cfg, spec))
    }
    binding = deployment_binding(cfg) if "authentication" in managed else {}
    if not _read_only():
        await suspend_rows(session, list(managed), sso_binding=binding)
        return

    # A rolling upgrade must leave the shared online revision intact for
    # replicas still serving traffic, including when this replica rolls back.
    for key, fields in managed.items():
        row = await load_row(session, key)
        if row is None:
            continue
        if not row.suspended or (
            key == "authentication" and deployment_binding_conflicts(row.value, binding)
        ):
            raise RuntimeError(
                f"Read-only settings conflict for {key} with deployment fields "
                f"{', '.join(fields)}. Restore the previous deployment inputs."
            )


async def _online_row(
    session: AsyncSession, cfg: Config, spec: SettingSpec
) -> Optional[SystemSetting]:
    if _deployment_managed(cfg, spec):
        return None
    row = await load_row(session, spec.key)
    return None if row is None or row.suspended else row


async def read_online(
    session: AsyncSession, cfg: Config, key: str
) -> Optional[tuple[int, dict]]:
    """Return the validated internal snapshot, including secrets, or no active row."""
    spec = _spec(key)
    row = await _online_row(session, cfg, spec)
    if row is None:
        return None
    return row.revision, read_values(spec, row)


def _public(cfg, spec, source, revision, values, suspended=False) -> SettingPublic:
    public = {
        name: values[name]
        for name in spec.schema.model_fields
        if name not in spec.secret_fields and name in values
    }
    hint = None
    if suspended:
        if "enabled" in public:
            public["enabled"] = False
        hint = "review_required"
    elif source == "settings" and spec.setup_hint:
        hint = spec.setup_hint(cfg, spec.key, public)
    return SettingPublic(
        key=spec.key,
        source=source,
        revision=revision,
        editable=source != "deployment" and not _read_only(),
        value=public,
        secrets_set=[name for name in spec.secret_fields if values.get(name)],
        locked_by=_locked_by(cfg, spec),
        key_ready=key_ready(),
        managed_export_enabled=(
            getattr(cfg, f"managed_{spec.key}", None) if spec.setup_hint else None
        ),
        hint=hint,
    )


async def get_setting(session: AsyncSession, cfg: Config, key: str) -> SettingPublic:
    spec = _spec(key)
    if _deployment_managed(cfg, spec):
        return _public(cfg, spec, "deployment", 0, spec.from_config(cfg))
    row = await load_row(session, key)
    if row is None:
        return _public(
            cfg, spec, "default", 0, validate_values(spec, spec.defaults(cfg))
        )
    return _public(
        cfg,
        spec,
        "settings",
        row.revision,
        read_values(spec, row),
        row.suspended,
    )


def _check_writable(cfg, spec):
    if _deployment_managed(cfg, spec):
        raise ConflictException("Settings are managed by the deployment")
    if _read_only():
        raise ConflictException("Settings are read-only on this server")


def _merge(spec, current, changes):
    if changes.keys() - spec.schema.model_fields.keys():
        raise InvalidException("Unknown settings field")
    try:
        values = (
            spec.merge(current=current.copy(), changes=changes)
            if spec.merge
            else {**current, **changes}
        )
        candidate = validate_values(spec, values)
    except (ValueError, TypeError, InvalidException):
        raise InvalidException("Invalid settings") from None

    if any(current.get(k) != candidate.get(k) for k in spec.binding_fields):
        if any(candidate.get(k) and k not in changes for k in spec.secret_fields):
            raise InvalidException(
                "Set or clear credentials when changing their target"
            )
    return candidate


async def _draft(session, cfg, spec, body):
    _check_writable(cfg, spec)
    row = await load_row(session, spec.key)
    if (row.revision if row else 0) != body.expected_revision:
        raise ConflictException(STALE)
    current = (
        read_values(spec, row) if row else validate_values(spec, spec.defaults(cfg))
    )
    explicit = set(row.value) if row else set()
    suspended = row is not None and row.suspended
    if suspended and "enabled" in current:
        current["enabled"] = False
    # Release the snapshot transaction before any network probe. A prepare
    # hook may then lock the group and keep that lock through the CAS write.
    await session.rollback()
    candidate = _merge(spec, current, body.changes)
    if spec.prepare:
        preparation = {**current, "_suspended": True} if suspended else current
        candidate = await _prepare(session, cfg, spec, preparation, candidate)
        candidate.pop("_suspended", None)
    return current, candidate, explicit


async def _prepare(session, cfg, spec, current, candidate):
    try:
        prepared = await spec.prepare(
            session=session, cfg=cfg, current=current, candidate=candidate
        )
        return validate_values(spec, prepared)
    except ClientFacingValidationError as exc:
        raise InvalidException(str(exc)) from None
    except ConflictException:
        raise ConflictException(
            "Settings conflict with the current configuration",
            details={"code": "settings_validation_conflict"},
        ) from None
    except ServiceUnavailableException:
        raise ServiceUnavailableException("Settings validation unavailable") from None
    except Exception:
        raise InvalidException("Settings validation failed") from None


async def test_setting(
    session: AsyncSession, cfg: Config, key: str, body: SettingUpdate
) -> SettingTestResult:
    spec = _spec(key)
    if spec.test is None:
        raise NotFoundException("Testing is unavailable for this group")
    current, candidate, _ = await _draft(session, cfg, spec, body)
    await session.rollback()
    try:
        result = await spec.test(
            session=session, cfg=cfg, current=current, candidate=candidate
        )
        return SettingTestResult.model_validate(result)
    except Exception:
        return SettingTestResult(ok=False, message="Settings test failed")


async def update_setting(
    session: AsyncSession, cfg: Config, key: str, body: SettingUpdate, actor: int
) -> SettingPublic:
    spec = _spec(key)
    if not body.changes:
        raise InvalidException("No changes supplied")
    current, candidate, explicit = await _draft(session, cfg, spec, body)
    _check_writable(cfg, spec)
    # Keep explicit false, zero and null, without materializing unrelated
    # defaults added to the schema since the row was first saved.
    explicit.update(body.changes)
    stored = {
        k: v
        for k, v in candidate.items()
        if k in explicit
        or k in spec.secret_fields
        or k.startswith("_")
        or v != current.get(k)
    }
    await save_values(session, spec, body.expected_revision, stored, actor)
    return _public(cfg, spec, "settings", body.expected_revision + 1, candidate)
