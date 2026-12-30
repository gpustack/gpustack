"""Apply the platform's log level to the Server process only."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict

from gpustack.config.config import Config
from gpustack.server import db
from gpustack.server.settings import SettingSpec, service
from gpustack.server.settings.reader import CachedSettingReader

logger = logging.getLogger(__name__)

_REFRESH_SECONDS = 5
LogLevel = Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class ServerLogging(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    log_level: LogLevel = "INFO"


def _runtime_default(cfg: Config) -> dict:
    # The temporary /debug/log_level and /config endpoints change the root
    # level. A persisted override changes only the GPUStack application logger.
    level = logging.getLevelName(logging.getLogger().getEffectiveLevel())
    return {"log_level": level} if level in get_args(LogLevel) else {}


SERVER_LOGGING = SettingSpec(
    key="server_logging",
    schema=ServerLogging,
    deployment_fields=("debug",),
    from_config=lambda cfg: {"log_level": "DEBUG" if cfg.debug else "INFO"},
    runtime_default=_runtime_default,
)

_active: dict[int, CachedSettingReader[ServerLogging]] = {}


def active_log_level(cfg: Config) -> Optional[str]:
    """Return the online override applied to this Server, if any."""
    reader = _active.get(id(cfg))
    return reader.value.log_level if reader and reader.value else None


@asynccontextmanager
async def server_logging(cfg: Config) -> AsyncIterator[None]:
    """Restore the inherited process level when the online setting retires."""
    if db.engine is None or service._deployment_managed(cfg, SERVER_LOGGING):
        yield
        return

    # Lowering the root logger would also enable verbose third-party HTTP and
    # database logs, which may contain credentials or request bodies.
    application = logging.getLogger("gpustack")
    original = application.level

    async def apply(revision: int, value: ServerLogging) -> None:
        application.setLevel(value.log_level)

    async def restore() -> None:
        application.setLevel(original)

    reader = CachedSettingReader(
        SERVER_LOGGING,
        interval=_REFRESH_SECONDS,
        session_factory=db.async_session,
        on_change=apply,
        on_stop=restore,
        on_warning=lambda message: logger.warning("Server logging: %s", message),
    )
    async with reader.running(cfg):
        _active[id(cfg)] = reader
        try:
            yield
        finally:
            _active.pop(id(cfg), None)
