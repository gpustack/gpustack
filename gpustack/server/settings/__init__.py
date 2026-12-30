"""System settings group definitions and registration."""

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Awaitable, Callable, Generic, Optional, TypeVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from gpustack.config.config import Config

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class SettingSpec(Generic[T]):
    """A platform setting group. Only declared schema fields accept user input."""

    key: str
    schema: type[T]
    deployment_fields: tuple[str, ...]
    from_config: Callable[["Config"], dict]
    secret_fields: tuple[str, ...] = ()
    binding_fields: tuple[str, ...] = ()
    merge: Optional[Callable[..., dict]] = None
    prepare: Optional[Callable[..., Awaitable[dict]]] = None
    test: Optional[Callable[..., Awaitable[dict]]] = None
    internal_default: Optional[Callable[["Config"], bool]] = None
    setup_hint: Optional[Callable[["Config", str, dict], Optional[str]]] = None
    runtime_default: Optional[Callable[["Config"], dict]] = None

    def defaults(self, cfg: "Config") -> dict:
        """Include process-local changes made through the runtime APIs."""
        return self.runtime_default(cfg) if self.runtime_default else {}


def register_groups(*specs: SettingSpec) -> dict[str, SettingSpec]:
    groups = {}
    for spec in specs:
        if spec.key in groups:
            raise ValueError(f"Duplicate settings group: {spec.key}")
        if not set(spec.secret_fields + spec.binding_fields).issubset(
            spec.schema.model_fields
        ):
            raise ValueError(f"Invalid settings field declaration for {spec.key}")
        groups[spec.key] = spec
    return groups


@lru_cache(maxsize=1)
def registered_groups() -> dict[str, SettingSpec]:
    # Consumers can import read_online without importing one another.
    from gpustack.server.settings.authentication import AUTHENTICATION
    from gpustack.server.settings.container_registry import CONTAINER_REGISTRY
    from gpustack.server.settings.external_url import SERVER_EXTERNAL_URL
    from gpustack.server.settings.server_logging import SERVER_LOGGING
    from gpustack.server.settings.observability import (
        TRACE_EXPORT,
        LOG_EXPORT,
        LOG_QUERY,
    )

    return register_groups(
        SERVER_EXTERNAL_URL,
        CONTAINER_REGISTRY,
        SERVER_LOGGING,
        AUTHENTICATION,
        TRACE_EXPORT,
        LOG_EXPORT,
        LOG_QUERY,
    )
