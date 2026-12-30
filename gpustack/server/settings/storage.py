"""Versioned settings storage and server-only credential encryption."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, ServiceUnavailableException
from gpustack.config.config import Config
from gpustack.schemas.system_settings import SystemSetting
from gpustack.server.settings import SettingSpec, T
from gpustack.utils.envs import is_docker_env
from gpustack.utils.file import CREDENTIAL_FILE_MODE
from gpustack.utils.path_security import resolve_safe_path

logger = logging.getLogger(__name__)

STALE = "Settings changed. Reload and try again."
INCOMPATIBLE = "Stored settings are incompatible with this server version."
UNAVAILABLE = "System settings storage is unavailable."

# A padded, URL-safe Base64 encoding of a 32-byte Fernet key.
_FERNET_KEY_LENGTH = 44
_deployment_key = None


def load_deployment_key() -> None:
    """Remove key material from the environment before spawning child processes."""
    global _deployment_key
    _deployment_key = os.environ.pop("GPUSTACK_SYSTEM_SETTINGS_KEY", None)


def _read_local_key(path: Path) -> str:
    def open_private(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=open_private) as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) & ~CREDENTIAL_FILE_MODE
        ):
            raise ValueError
        # Permit one terminal newline and detect extra bytes without reading
        # an unbounded file. The Base64 decoder alone ignores trailing junk.
        key = stream.read(_FERNET_KEY_LENGTH + 2).removesuffix(b"\n")
        if len(key) != _FERNET_KEY_LENGTH:
            raise ValueError
        Fernet(key)
        return key.decode("ascii")


def _create_local_key(path: Path) -> str:
    # Publish a complete private file without replacing a concurrent creator's
    # key. Always use the published copy, even when our own link succeeded.
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(Fernet.generate_key())
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass
    return _read_local_key(path)


async def initialize_settings_key(session: AsyncSession, cfg: Config) -> None:
    """Load a local key only for a Docker Server with its own database."""
    global _deployment_key
    if _deployment_key is not None:
        if not key_ready():
            logger.error("Invalid GPUSTACK_SYSTEM_SETTINGS_KEY. Check the Fernet keys.")
        return
    if (
        cfg.database_url is not None
        or cfg.server_url is not None
        or "KUBERNETES_SERVICE_HOST" in os.environ
        or not is_docker_env()
    ):
        return
    try:
        path = resolve_safe_path(cfg.data_dir) / "system_settings_key"
        try:
            _deployment_key = _read_local_key(path)
        except FileNotFoundError:
            # Suspended groups and newer formats still need their original key.
            result = await session.exec(
                select(SystemSetting.key)
                .where(SystemSetting.encrypted_secrets.is_not(None))
                .limit(1)
            )
            if result.first() is not None:
                logger.error("Missing system_settings_key. Restore the original key.")
                return
            _deployment_key = _create_local_key(path)
    except (OSError, ValueError):
        logger.error(
            "Cannot use system_settings_key. Check its contents and permissions."
        )


def _key_unavailable() -> ServiceUnavailableException:
    return ServiceUnavailableException(
        "Settings credentials unavailable",
        details={"code": "settings_key_unavailable"},
    )


def _cipher() -> MultiFernet:
    try:
        # During rotation, read all keys and encrypt with the first.
        keys = [key.strip() for key in (_deployment_key or "").split(",")]
        if any(len(key) != _FERNET_KEY_LENGTH for key in keys):
            raise ValueError
        return MultiFernet([Fernet(key) for key in keys])
    except ValueError:
        raise _key_unavailable() from None


def key_ready() -> bool:
    """Report local encryption capability without probing any stored credential."""
    try:
        _cipher()
        return True
    except ServiceUnavailableException:
        return False


def encrypt_secrets(key: str, revision: int, secrets: dict) -> Optional[str]:
    if not secrets:
        return None
    payload = json.dumps([key, revision, secrets]).encode()
    return _cipher().encrypt(payload).decode()


def decrypt_secrets(key: str, revision: int, token: Optional[str]) -> dict:
    if token is None:
        return {}
    try:
        plaintext = _cipher().decrypt(token)
    except InvalidToken:
        raise _key_unavailable() from None
    try:
        group, version, values = json.loads(plaintext)
        if group != key or version != revision or not isinstance(values, dict):
            raise ValueError
        return values
    except (TypeError, ValueError):
        raise ConflictException(INCOMPATIBLE) from None


async def load_row(session: AsyncSession, key: str) -> Optional[SystemSetting]:
    try:
        return await session.get(SystemSetting, key, populate_existing=True)
    except SQLAlchemyError:
        raise ServiceUnavailableException(UNAVAILABLE) from None


async def lock_revision(session: AsyncSession, key: str) -> int:
    """Lock an existing group for the rest of the caller's transaction."""
    try:
        result = await session.exec(
            select(SystemSetting.revision)
            .where(SystemSetting.key == key)
            .with_for_update()
        )
        return result.one_or_none() or 0
    except SQLAlchemyError:
        raise ServiceUnavailableException(UNAVAILABLE) from None


def validate_model(spec: SettingSpec[T], values: dict) -> T:
    """Keep internal metadata outside the schema and its validators."""
    return spec.schema.model_validate(
        {k: v for k, v in values.items() if not k.startswith("_")}, strict=True
    )


def _with_metadata(model: T, values: dict) -> dict:
    private = {k: v for k, v in values.items() if k.startswith("_")}
    return {**model.model_dump(mode="json"), **private}


def validate_values(spec: SettingSpec, values: dict) -> dict:
    return _with_metadata(validate_model(spec, values), values)


def read_model(spec: SettingSpec[T], row: SystemSetting) -> T:
    if row.format_version != 1 or not isinstance(row.value, dict):
        raise ConflictException(INCOMPATIBLE)
    # Deployment takeover advances the edit revision without rewriting the
    # ciphertext. This works even if the deployment has no online key.
    secrets = decrypt_secrets(
        spec.key, row.revision - int(row.suspended), row.encrypted_secrets
    )
    if set(spec.secret_fields).intersection(row.value) or (
        secrets.keys() - set(spec.secret_fields)
    ):
        raise ConflictException(INCOMPATIBLE)
    try:
        return validate_model(spec, {**row.value, **secrets})
    except (ValueError, TypeError):
        raise ConflictException(INCOMPATIBLE) from None


def read_values(spec: SettingSpec, row: SystemSetting) -> dict:
    try:
        return _with_metadata(read_model(spec, row), row.value)
    except (ValueError, TypeError):
        raise ConflictException(INCOMPATIBLE) from None


async def save_values(
    session: AsyncSession,
    spec: SettingSpec,
    expected: int,
    values: dict,
    actor: int,
) -> None:
    secrets = {
        k: values[k] for k in spec.secret_fields if values.get(k) not in (None, "")
    }
    data = dict(
        format_version=1,
        revision=expected + 1,
        value={k: v for k, v in values.items() if k not in spec.secret_fields},
        encrypted_secrets=encrypt_secrets(spec.key, expected + 1, secrets),
        updated_by=actor,
        updated_at=datetime.now(timezone.utc),
        suspended=False,
    )
    try:
        if expected == 0:
            session.add(SystemSetting(key=spec.key, **data))
        else:
            result = await session.execute(
                update(SystemSetting)
                .where(
                    SystemSetting.key == spec.key,
                    SystemSetting.revision == expected,
                    SystemSetting.format_version == 1,
                )
                .values(**data)
                .execution_options(synchronize_session=False)
            )
            if result.rowcount != 1:
                raise ConflictException(STALE)
        await session.commit()
    except (IntegrityError, ConflictException):
        await session.rollback()
        raise ConflictException(STALE) from None
    except SQLAlchemyError:
        await session.rollback()
        raise ServiceUnavailableException(UNAVAILABLE) from None


async def _record_deployment_binding(session: AsyncSession, binding: dict) -> None:
    # Insert before taking any row locks. Concurrent first starts can race on
    # the primary key, in which case the winner's row is locked below.
    key = "authentication"
    if await session.get(SystemSetting, key) is None:
        session.add(
            SystemSetting(
                key=key,
                format_version=1,
                revision=1,
                suspended=True,
                value={"_deployment_bindings": binding},
                updated_at=datetime.now(timezone.utc),
            )
        )
        try:
            await session.flush()
            return
        except IntegrityError:
            await session.rollback()

    row = await session.get(
        SystemSetting, key, with_for_update=True, populate_existing=True
    )
    if row is None or row.format_version != 1 or not isinstance(row.value, dict):
        raise ConflictException(INCOMPATIBLE)
    # Suspension advances the edit revision only once. Leave any encrypted
    # online credentials bound to their original revision, even on a restart.
    bindings = {**row.value.get("_deployment_bindings", {}), **binding}
    row.value = {**row.value, "_deployment_bindings": bindings}


async def suspend_rows(
    session: AsyncSession, keys: list[str], *, sso_binding: Optional[dict] = None
) -> None:
    if not keys:
        return
    statement = (
        update(SystemSetting)
        .where(
            SystemSetting.key.in_(keys),
            SystemSetting.suspended.is_(False),
            SystemSetting.format_version == 1,
        )
        .values(
            suspended=True,
            revision=SystemSetting.revision + 1,
            updated_by=None,
            updated_at=datetime.now(timezone.utc),
        )
    )
    try:
        if sso_binding:
            await _record_deployment_binding(session, sso_binding)
        await session.execute(statement)
        await session.commit()
    except ConflictException:
        await session.rollback()
        raise
    except SQLAlchemyError as exc:
        await session.rollback()
        logger.error(
            "Failed to suspend deployment-managed settings (%s)", type(exc).__name__
        )
        raise ServiceUnavailableException(UNAVAILABLE) from None
