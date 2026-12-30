"""Request and process-local settings for trusted consumers only."""

import asyncio
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from inspect import isawaitable
from typing import (
    AsyncContextManager,
    AsyncIterator,
    Awaitable,
    Callable,
    Generic,
    Literal,
    Optional,
    TypeVar,
)

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.config.config import Config
from gpustack.server.db import async_session
from gpustack.server.settings import SettingSpec, T, service
from gpustack.server.settings.storage import INCOMPATIBLE, read_model, validate_model


@dataclass(frozen=True)
class SettingSnapshot(Generic[T]):
    """A validated group, including credentials but excluding private metadata."""

    key: str
    source: Literal["default", "deployment", "settings"]
    revision: int
    value: T = field(repr=False)


async def read_online_typed(
    session: AsyncSession, cfg: Config, spec: SettingSpec[T] | str
) -> Optional[SettingSnapshot[T]]:
    """Read only active online settings, leaving deployment handling to the caller."""
    if isinstance(spec, str):
        spec = service._spec(spec)
    row = await service._online_row(session, cfg, spec)
    if row is None:
        return None
    return SettingSnapshot(spec.key, "settings", row.revision, read_model(spec, row))


async def read_effective(
    session: AsyncSession, cfg: Config, spec: SettingSpec[T] | str
) -> SettingSnapshot[T]:
    """Resolve a registered group. Only online snapshots have an edit revision."""
    if isinstance(spec, str):
        spec = service._spec(spec)
    online = await read_online_typed(session, cfg, spec)
    if online is not None:
        return online
    try:
        if service._deployment_managed(cfg, spec):
            value = validate_model(spec, spec.from_config(cfg))
            return SettingSnapshot(spec.key, "deployment", 0, value)
        return SettingSnapshot(
            spec.key, "default", 0, validate_model(spec, spec.defaults(cfg))
        )
    except Exception:
        raise ConflictException(INCOMPATIBLE) from None


V = TypeVar("V")
SessionFactory = Callable[[], AsyncContextManager[AsyncSession]]
WarningHandler = Callable[[str], Optional[Awaitable[None]]]


class OnlineSettingPoller(ABC, Generic[V]):
    """Poll a validated online row and retire consumers before changing revisions.

    Callbacks run serially. The old value is hidden before on_stop runs, and a
    new value is published only after on_change succeeds. Callbacks must not
    call refresh or stop on the same reader.
    """

    def __init__(
        self,
        key: str,
        interval: float,
        *,
        session_factory: SessionFactory = async_session,
        on_change: Optional[Callable[[int, V], Awaitable[None]]] = None,
        on_stop: Optional[Callable[[], Awaitable[None]]] = None,
        on_warning: Optional[WarningHandler] = None,
        keep_last_on_error: bool = False,
    ):
        self.key = key
        self.revision: Optional[int] = None
        self.latest_revision = 0
        self.value: Optional[V] = None
        self._interval = interval
        self._session_factory = session_factory
        self._on_change = on_change
        self._on_stop = on_stop
        self._on_warning = on_warning
        self._keep_last_on_error = keep_last_on_error
        self._stopped = asyncio.Event()
        self._lock = asyncio.Lock()
        self._reading: Optional[asyncio.Timeout] = None

    @abstractmethod
    async def _read(
        self, session: AsyncSession, cfg: Config
    ) -> Optional[tuple[int, Optional[V]]]:
        """Return no row, a disabled revision, or a revision with its active value."""

    async def _notify_warning(self, warning: str) -> None:
        if self._on_warning:
            result = self._on_warning(warning)
            if isawaitable(result):
                await result

    async def _retire(self, warning: Optional[str] = None) -> None:
        active = self.value is not None
        self.value = self.revision = None
        try:
            if active and self._on_stop:
                await self._on_stop()
            if warning:
                await self._notify_warning(warning)
        except Exception:
            # A failed cleanup cannot safely be followed by another activation.
            self._stopped.set()
            raise RuntimeError("Settings reader callback failed") from None

    async def _load(self, cfg: Config) -> Optional[tuple[int, Optional[V]]]:
        async with asyncio.timeout(self._interval) as timeout:
            self._reading = timeout
            try:
                async with self._session_factory() as session:
                    return await self._read(session, cfg)
            finally:
                self._reading = None

    async def refresh(self, cfg: Config) -> None:
        """Refresh once. An older revision cannot replace a newer snapshot."""
        async with self._lock:
            if self._stopped.is_set():
                return
            try:
                online = await self._load(cfg)
            except Exception:
                if self._stopped.is_set():
                    await self._retire()
                elif self._keep_last_on_error:
                    await self._notify_warning("Cannot load settings.")
                else:
                    await self._retire("Cannot load settings.")
                return

            if online is None or self._stopped.is_set():
                await self._retire()
                return
            revision, value = online
            # Keep the high-water mark even when an error cleared the active value.
            if revision < self.latest_revision:
                await self._retire("Stale settings revision.")
                return
            self.latest_revision = revision
            if revision == self.revision:
                return
            await self._retire()
            if self._stopped.is_set():
                return
            if value is not None and self._on_change:
                try:
                    await self._on_change(revision, value)
                except Exception:
                    await self._retire("Cannot apply settings.")
                    return
            self.value = value
            self.revision = revision

    async def _poll(self, cfg: Config) -> None:
        while not self._stopped.is_set():
            try:
                async with asyncio.timeout(self._interval):
                    await self._stopped.wait()
            except TimeoutError:
                await self.refresh(cfg)

    async def run(self, cfg: Config) -> None:
        """Refresh immediately, then wait between reads until stopped."""
        try:
            await self.refresh(cfg)
            await self._poll(cfg)
        finally:
            await self.stop()

    @asynccontextmanager
    async def running(self, cfg: Config) -> AsyncIterator[None]:
        """Load before serving requests and own the background refresh task."""
        await self.refresh(cfg)
        task = asyncio.create_task(self._poll(cfg))
        try:
            yield
        finally:
            await self.stop()
            await task

    async def stop(self) -> None:
        """Wake the polling loop and release resources for the active revision."""
        self._stopped.set()
        # Interrupt only the session read, leaving the caller's task alive.
        if self._reading is not None and not self._reading.expired():
            self._reading.reschedule(asyncio.get_running_loop().time())
        async with self._lock:
            await self._retire()


class CachedSettingReader(OnlineSettingPoller[T]):
    """Cache the typed value of an enabled online group between refreshes.

    Groups without an enabled flag are active whenever an online row exists.
    An explicit disable advances the revision but leaves the value empty.
    """

    def __init__(self, spec: SettingSpec[T] | str, interval: float, **kwargs):
        if isinstance(spec, str):
            spec = service._spec(spec)
        super().__init__(spec.key, interval, **kwargs)
        self._spec = spec

    async def _read(self, session, cfg):
        online = await read_online_typed(session, cfg, self._spec)
        if online is None:
            return None
        enabled = getattr(online.value, "enabled", True)
        return online.revision, online.value if enabled else None
