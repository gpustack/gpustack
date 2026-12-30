"""Default registry for new worker registrations and deployment manifests."""

from contextlib import asynccontextmanager
import logging
import re
from typing import AsyncIterator, Optional

from pydantic import BaseModel, ConfigDict, field_validator

from gpustack.config.config import Config
from gpustack.server import db
from gpustack.server.settings import SettingSpec, service
from gpustack.server.settings.reader import CachedSettingReader
from gpustack.utils.url_security import validate_http_url, validate_resolved_addresses

logger = logging.getLogger(__name__)
_KEY = "system_default_container_registry"
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_PATH_COMPONENT = re.compile(r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*")


class ContainerRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    system_default_container_registry: Optional[str] = None

    @field_validator("system_default_container_registry")
    @classmethod
    def validate_registry(cls, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        # An image prefix has no scheme. Reuse URL authority and port validation
        # without resolving a host that may only exist on the worker network.
        parsed = validate_http_url(
            f"https://{value}", allow_query=False, allow_fragment=False
        )
        host = parsed.hostname
        authority = f"[{host}]" if ":" in host else host
        if parsed.port:
            authority += f":{parsed.port}"
        if parsed.netloc.lower() != authority or "%" in host:
            raise ValueError("Invalid registry authority")
        if ":" in host or re.fullmatch(r"[0-9.]+", host):
            validate_resolved_addresses(host, [host])
        elif len(host) > 253 or not all(
            _HOST_LABEL.fullmatch(label) for label in host.split(".")
        ):
            raise ValueError("Invalid registry host")
        # Docker treats an unqualified first segment as a Hub namespace.
        if "." not in authority and ":" not in authority and host != "localhost":
            raise ValueError("A short registry host requires a port")
        path = value.removesuffix("/").split("/")[1:]
        if not all(_PATH_COMPONENT.fullmatch(part) for part in path):
            raise ValueError("Invalid registry namespace")
        return "/".join([authority, *path])


def public_registry(value: Optional[str]) -> Optional[str]:
    """Keep legacy deployment strings containing credentials out of responses."""
    try:
        return ContainerRegistry(
            system_default_container_registry=value
        ).system_default_container_registry
    except ValueError:
        return None


def _from_config(cfg: Config) -> dict:
    return {_KEY: public_registry(cfg.system_default_container_registry)}


CONTAINER_REGISTRY = SettingSpec(
    key=_KEY,
    schema=ContainerRegistry,
    deployment_fields=(_KEY,),
    from_config=_from_config,
    runtime_default=_from_config,
)

_readers: dict[int, CachedSettingReader[ContainerRegistry]] = {}


def _online_registry(cfg: Config) -> Optional[ContainerRegistry]:
    reader = _readers.get(id(cfg))
    return reader.value if reader else None


def has_registry_setting(cfg: Config) -> bool:
    """An explicitly cleared online registry still owns the setting."""
    return _online_registry(cfg) is not None


def effective_registry(cfg: Config) -> Optional[str]:
    """Return the server default without changing startup or worker configuration."""
    online = _online_registry(cfg)
    if online is not None:
        return online.system_default_container_registry
    return getattr(cfg, _KEY, None)


@asynccontextmanager
async def container_registry(
    cfg: Config,
) -> AsyncIterator[Optional[CachedSettingReader[ContainerRegistry]]]:
    """Keep one online snapshot for synchronous consumers during the app lifespan."""
    if db.engine is None or service._deployment_managed(cfg, CONTAINER_REGISTRY):
        yield None
        return
    reader = CachedSettingReader(
        CONTAINER_REGISTRY,
        interval=5,
        session_factory=db.async_session,
        # A transient read failure must not change the image source for new workers.
        keep_last_on_error=True,
        on_warning=lambda warning: logger.warning("Default registry: %s", warning),
    )
    async with reader.running(cfg):
        _readers[id(cfg)] = reader
        try:
            yield reader
        finally:
            _readers.pop(id(cfg), None)
