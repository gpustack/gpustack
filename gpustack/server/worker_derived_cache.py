"""Shared singleflight versioned TTL cache primitive for Worker-derived views.

Centralizes the common large-fleet read-cache contract across routes, services,
and scheduler helpers:
- Dialect-aware read transaction release before singleflight lock waits so
  concurrent cold-cache bursts never exhaust the shared DB connection pool.
- Snapshot-safe version guards (``prepare_worker_cache_read`` +
  ``worker_cache_version`` + local invalidation version) so MySQL / OceanBase
  REPEATABLE READ transactions never write stale snapshots into the cache.
- Event-loop-keyed bounded singleflight locks and bounded oldest-entry eviction.
- Automatic registration with post-commit hooks, HA remote event listeners, and
  global cache-clear hooks.
"""

import asyncio
from time import monotonic
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Generic,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import event_bus, event_field
from gpustack.server.cache import register_cache_clear_hook

K = TypeVar("K")
V = TypeVar("V")

_worker_cache_version = 0


def worker_cache_version() -> int:
    """Return a monotonically increasing version bumped on worker ORM/remote events."""
    return _worker_cache_version


def bump_worker_cache_version(_event: Any = None) -> None:
    global _worker_cache_version
    _worker_cache_version += 1


register_post_commit_hook("worker", bump_worker_cache_version)
event_bus.add_remote_event_listener("worker", bump_worker_cache_version)


def session_dialect_name(session: Any) -> Optional[str]:
    """Return the SQLAlchemy dialect name for a real DB session, or None for mocks."""
    if session is None or not isinstance(session, AsyncSession):
        return None
    bind = getattr(session, "bind", None)
    if bind is None:
        get_bind = getattr(session, "get_bind", None)
        if callable(get_bind):
            try:
                bind = get_bind()
            except Exception:
                bind = None
    name = getattr(getattr(bind, "dialect", None), "name", None)
    if isinstance(name, str) and name in ("postgresql", "mysql", "sqlite"):
        return name
    return None


async def release_clean_read_transaction(session: Any) -> bool:
    """End an open clean read transaction on any dialect so its pooled DB
    connection is returned before waiting on a singleflight lock or invoking a
    helper that acquires its own session."""
    if not isinstance(session, AsyncSession):
        return False
    if session.new or session.dirty or session.deleted:
        return False
    if not session.in_transaction():
        return True
    sync_session = getattr(session, "sync_session", session)
    if not getattr(sync_session, "expire_on_commit", True) or not session.identity_map:
        await session.commit()
        return True
    return False


async def prepare_worker_cache_read(
    session: Any,
    *,
    allow_commit: bool = False,
) -> Optional[int]:
    """Return a ``worker_cache_version()`` safe to guard a TTL cache fill on
    ``session``, or ``None`` if the caller must skip writing to the cache.

    Always reuses ``session`` (never checking out a second connection from the
    shared DB pool, which would deadlock under concurrency when the pool is full):
    - PostgreSQL / openGauss run at READ COMMITTED by default, so a clean
      session observes committed worker rows without ending its transaction.
    - MySQL / OceanBase (REPEATABLE READ) and SQLite snapshot transactions keep
      the snapshot from an earlier query until that transaction ends. Clean
      read-only callers with ``allow_commit=True`` end the prior transaction via
      ``await session.commit()`` when ``expire_on_commit`` is False (or no ORM
      objects are loaded in ``identity_map``), then capture the version. Callers
      that cannot end their transaction (``allow_commit=False``, e.g.
      ``cluster_vendors``) read on ``session`` and skip caching.
    """
    if not isinstance(session, AsyncSession):
        return None
    if session.new or session.dirty or session.deleted:
        return None
    dialect = session_dialect_name(session)
    if dialect == "postgresql":
        return worker_cache_version()
    if dialect in ("mysql", "sqlite"):
        if not session.in_transaction():
            return worker_cache_version()
        sync_session = getattr(session, "sync_session", session)
        if allow_commit and (
            not getattr(sync_session, "expire_on_commit", True)
            or not session.identity_map
        ):
            await session.commit()
            return worker_cache_version()
        return None
    return None


class SingleflightLockPool:
    """Event-loop-keyed bounded pool of ``asyncio.Lock`` instances."""

    def __init__(self, max_locks: int = 64) -> None:
        self._max_locks = max_locks
        self._locks: Dict[Tuple[int, Any], asyncio.Lock] = {}

    def get(self, key: Any) -> asyncio.Lock:
        loop_key = (id(asyncio.get_running_loop()), key)
        lock = self._locks.get(loop_key)
        if lock is None:
            if len(self._locks) >= self._max_locks:
                for stale_key in [
                    k for k, existing in self._locks.items() if not existing.locked()
                ]:
                    self._locks.pop(stale_key, None)
            lock = asyncio.Lock()
            self._locks[loop_key] = lock
        return lock


class WorkerDerivedCache(Generic[K, V]):
    """Bounded, singleflight, version-guarded TTL cache for Worker-derived views."""

    def __init__(
        self,
        *,
        ttl: Union[float, Callable[[V], float]],
        max_entries: Optional[int] = 64,
        max_locks: int = 64,
        topics: Sequence[str] = ("worker",),
        cluster_id_matcher: Optional[Callable[[K, int], bool]] = None,
        register_hooks: bool = True,
    ) -> None:
        self._ttl = ttl
        self._max_entries = max_entries
        self._cluster_id_matcher = cluster_id_matcher
        self._locks = SingleflightLockPool(max_locks=max_locks)
        self.entries: Dict[K, Tuple[float, V]] = {}
        self._version = 0

        if register_hooks:
            for topic in topics:
                register_post_commit_hook(topic, self.on_event)
                event_bus.add_remote_event_listener(topic, self.on_event)
            register_cache_clear_hook(self.invalidate)

    @property
    def version(self) -> int:
        return self._version

    def _entry_ttl(self, value: V) -> float:
        if callable(self._ttl):
            return self._ttl(value)
        return self._ttl

    def lock(self, key: Any) -> asyncio.Lock:
        return self._locks.get(key)

    def get(
        self,
        key: K,
        *,
        now: Optional[float] = None,
        validator: Optional[Callable[[V], bool]] = None,
    ) -> Optional[V]:
        cached = self.entries.get(key)
        if cached is None:
            return None
        ts, value = cached
        if validator is not None and not validator(value):
            return None
        current = monotonic() if now is None else now
        if (current - ts) < self._entry_ttl(value):
            return value
        return None

    def set(self, key: K, value: V, *, now: Optional[float] = None) -> None:
        if (
            self._max_entries is not None
            and key not in self.entries
            and len(self.entries) >= self._max_entries
        ):
            oldest_key = min(self.entries, key=lambda k: self.entries[k][0])
            self.entries.pop(oldest_key, None)
        self.entries[key] = (monotonic() if now is None else now, value)

    def pop(self, key: K) -> None:
        self.entries.pop(key, None)

    def invalidate(self, cluster_id: Optional[int] = None) -> None:
        self._version += 1
        if cluster_id is None or self._cluster_id_matcher is None:
            self.entries.clear()
            return
        stale_keys = [
            key
            for key in list(self.entries.keys())
            if self._cluster_id_matcher(key, cluster_id)
        ]
        for key in stale_keys:
            self.entries.pop(key, None)

    def on_event(self, event: Any) -> None:
        if self._cluster_id_matcher is None:
            self.invalidate(None)
            return
        changed = getattr(event, "changed_fields", None)
        if isinstance(changed, dict) and "cluster_id" in changed:
            self.invalidate(None)
            return
        cluster_id = event_field(getattr(event, "data", None), "cluster_id")
        self.invalidate(cluster_id if isinstance(cluster_id, int) else None)

    async def get_or_load(
        self,
        session: Any,
        key: K,
        loader: Callable[[], Awaitable[Tuple[V, bool]]],
        *,
        allow_commit: bool,
        singleflight: bool = True,
        validator: Optional[Callable[[V], bool]] = None,
    ) -> V:
        """Return a fresh cached value or compute one via ``loader``.

        ``loader`` returns ``(value, should_cache)``. Passing
        ``allow_commit=True`` may commit an open clean read transaction on
        ``session`` (before waiting on the per-key singleflight lock and before
        taking a fresh MySQL/OceanBase/SQLite snapshot), so callers holding a
        multi-query snapshot transaction must pass ``allow_commit=False``.
        """
        cached = self.get(key, validator=validator)
        if cached is not None:
            return cached

        if not singleflight:
            return await self._load_and_store(
                session, key, loader, allow_commit=allow_commit
            )

        if allow_commit:
            await release_clean_read_transaction(session)
        async with self.lock(key):
            cached = self.get(key, validator=validator)
            if cached is not None:
                return cached
            return await self._load_and_store(
                session, key, loader, allow_commit=allow_commit
            )

    async def _load_and_store(
        self,
        session: Any,
        key: K,
        loader: Callable[[], Awaitable[Tuple[V, bool]]],
        *,
        allow_commit: bool,
    ) -> V:
        local_version = self._version
        worker_version = await prepare_worker_cache_read(
            session, allow_commit=allow_commit
        )
        value, should_cache = await loader()
        if (
            should_cache
            and worker_version is not None
            and worker_cache_version() == worker_version
            and self._version == local_version
        ):
            self.set(key, value)
        elif not should_cache:
            self.pop(key)
        return value
