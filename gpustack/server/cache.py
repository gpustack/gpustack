import inspect
import asyncio
import random
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4
import logging
import functools
from typing import Any, Callable, Iterator, Optional, TYPE_CHECKING, Union
from cachetools import LRUCache, TTLCache
from aiocache import Cache, BaseCache, SimpleMemoryCache
from aiocache.serializers import NullSerializer

from gpustack import envs
from gpustack.server.coordinator.base import Event, EventType

if TYPE_CHECKING:
    from gpustack.server.coordinator.base import Coordinator

logger = logging.getLogger(__name__)

# Cache keys can contain authentication credentials and must not appear in logs.
cache = Cache(Cache.MEMORY)
_cache_clear_hooks: list[Callable[[], None]] = []
_registered_negative_caches: list["NegativeCache"] = []
_orig_cache_clear = cache.clear


class NegativeCache(TTLCache):
    """Keys known to be absent, bounded in size and age.

    ``generation`` advances on every ``clear()`` so that a lookup already in
    flight when the cache is cleared does not store its outdated miss.
    """

    def __init__(self, maxsize: int, ttl: float):
        super().__init__(maxsize=maxsize, ttl=ttl)
        self.generation = 0

    def clear(self) -> None:
        self.generation += 1
        super().clear()


def _evict_negative_caches(key: str) -> None:
    for neg_cache in _registered_negative_caches:
        neg_cache.pop(key, None)


def register_cache_clear_hook(callback: Callable[[], None]) -> None:
    """Register a synchronous callback invoked whenever ``cache.clear()`` runs."""
    if callback not in _cache_clear_hooks:
        _cache_clear_hooks.append(callback)


async def _cache_clear_with_hooks(*args, **kwargs):
    result = await _orig_cache_clear(*args, **kwargs)
    for neg_cache in _registered_negative_caches:
        neg_cache.clear()
    for hook in list(_cache_clear_hooks):
        try:
            hook()
        except Exception:
            logger.debug("Cache clear hook failed", exc_info=True)
    return result


cache.clear = _cache_clear_with_hooks
# Cache locks for locked_cached decorator
# Locks are created per cache key and should be cleaned up when cache expires
# Using LRUCache from cachetools for automatic LRU eviction
_cache_locks: LRUCache[str, asyncio.Lock] = LRUCache(
    maxsize=envs.SERVER_CACHE_LOCKS_MAX_SIZE
)
# Monotonic per-key mutation version so an in-flight locked_cached read cannot
# store a stale snapshot after a concurrent invalidation or write-through.
_cache_version_seq: int = 0
_cache_versions: LRUCache[str, int] = LRUCache(maxsize=envs.SERVER_CACHE_LOCKS_MAX_SIZE)


def _bump_cache_version(key: str) -> int:
    global _cache_version_seq
    _cache_version_seq += 1
    _cache_versions[key] = _cache_version_seq
    return _cache_version_seq


# Global coordinator reference for distributed cache synchronization
_coordinator: Optional["Coordinator"] = None
# Strong references to background cache invalidation tasks until completion.
_pending_tasks: set[asyncio.Task] = set()


def _on_cache_task_done(task: asyncio.Task) -> None:
    _pending_tasks.discard(task)
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logger.warning("Background cache task failed (%s)", type(exc).__name__)


def _spawn_cache_task(coro) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        coro.close()
        return
    task = loop.create_task(coro)
    _pending_tasks.add(task)
    task.add_done_callback(_on_cache_task_done)


def set_coordinator(coordinator: Optional["Coordinator"]) -> None:
    """Set the coordinator for distributed cache synchronization.

    This is called during server startup to enable cache invalidation
    broadcasting across instances.
    """
    global _coordinator
    _coordinator = coordinator
    if coordinator:
        # Subscribe to cache invalidation events
        coordinator.subscribe("cache", _handle_cache_invalidate)
        logger.debug("Distributed cache synchronization enabled")


def is_distributed_cache_enabled() -> bool:
    """Return True when a multi-replica coordinator is configured."""
    return _coordinator is not None and bool(
        getattr(_coordinator, "is_distributed", True)
    )


def _handle_cache_invalidate(event: "Event") -> None:
    """Handle cache invalidation events from other instances."""
    if event.type == EventType.DELETED and event.data:
        key = event.data.get("key")
        if key:
            _spawn_cache_task(_local_delete_cache(key))


async def _local_delete_cache(key: str) -> None:
    """Delete cache locally without broadcasting (for remote events)."""
    logger.trace("Deleting cache entry (from remote)")
    _evict_negative_caches(key)
    if not _fast_delete_memory_cache_key(key):
        _bump_cache_version(key)
        await cache.delete(key)
        _cache_locks.pop(key, None)


async def _broadcast_invalidation(key: str) -> None:
    """Broadcast cache invalidation to other instances."""
    if _coordinator is None:
        return

    try:
        await _coordinator.publish(
            "cache", Event(type=EventType.DELETED, data={"key": key})
        )
        logger.trace("Broadcasted cache invalidation")
    except Exception as e:
        logger.warning("Failed to broadcast cache invalidation (%s)", type(e).__name__)


# Cached normalized signature metadata per underlying function for build_cache_key:
# fn -> (normalized_sig, qualname, positional_param_count, allow_positional_fast_path)
_SIG_CACHE: dict = {}


def _get_cached_signature(func: Callable):
    raw_func = getattr(func, "__func__", func)
    is_bound = hasattr(func, "__self__")
    cache_id = (raw_func, is_bound)
    entry = _SIG_CACHE.get(cache_id)
    if entry is not None:
        return entry
    sig = inspect.signature(func)
    params = list(sig.parameters.values())
    # locked_cached.decorator strips 'self' before calling here, but unbound
    # functions still have 'self' in their signature. Strip it so keys match
    # when delete_cache_by_key is called with a bound method (no self in sig).
    if params and params[0].name in ("self", "cls") and not is_bound:
        params = params[1:]
        sig = sig.replace(parameters=params)
    allow_fast = all(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        for p in params
    )
    single_param_name = params[0].name if allow_fast and len(params) == 1 else None
    entry = (sig, func.__qualname__, len(params), allow_fast, single_param_name)
    _SIG_CACHE[cache_id] = entry
    return entry


def build_cache_key(func: Callable, *args, **kwargs):
    sig, qualname, param_count, allow_fast, single_param_name = _get_cached_signature(
        func
    )
    if allow_fast:
        if not kwargs and len(args) == param_count:
            return qualname + str(args)
        if not args and single_param_name is not None and len(kwargs) == 1:
            if single_param_name in kwargs:
                return qualname + str((kwargs[single_param_name],))
    try:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        # bound.arguments follows declaration order, so kwargs ordering is stable.
        return qualname + str(tuple(bound.arguments.values()))
    except TypeError:
        # Fallback for callers that pass args not matching the function signature
        # (e.g. build_cache_key used as a manual key-construction helper).
        # Sort kwargs for a stable key regardless of call-site ordering.
        return qualname + str(args) + str(sorted(kwargs.items()))


async def delete_cache_by_key(
    func=None, *args, sync_coordinator: bool = True, **kwargs
):
    """Delete cache by key or function.

    Args:
        func: The cached function (optional)
        *args: Arguments to build the cache key
        sync_coordinator: Whether to broadcast invalidation to other instances via coordinator.
                         Default is True for security-sensitive data.
                         Set to False for high-frequency, non-critical caches (e.g., Worker status).
        **kwargs: Additional arguments including `_key` for explicit key
    """
    key = kwargs.pop("_key", None)
    if key is None:
        if func is None:
            raise ValueError("Either func or key must be provided")
        key = build_cache_key(func, *args, **kwargs)
    logger.trace("Deleting cache entry")
    _evict_negative_caches(key)
    if not _fast_delete_memory_cache_key(key):
        _bump_cache_version(key)
        await cache.delete(key)
        _cache_locks.pop(key, None)

    # Broadcast to other instances via coordinator
    if sync_coordinator:
        await _broadcast_invalidation(key)


def _is_fast_memory_cache(target_cache: BaseCache) -> bool:
    """True when ``target_cache`` is an unmodified ``SimpleMemoryCache`` whose
    internal ``_cache`` / ``_handlers`` dicts can be accessed directly."""
    return (
        type(target_cache) is SimpleMemoryCache
        and target_cache.namespace is None
        and not target_cache.plugins
        and isinstance(target_cache.serializer, NullSerializer)
        and hasattr(target_cache, "_cache")
        and hasattr(target_cache, "_handlers")
    )


def _fast_delete_memory_cache_key(key: str) -> bool:
    """Synchronously evict ``key`` from the default in-memory cache."""
    _evict_negative_caches(key)
    if not _is_fast_memory_cache(cache):
        return False
    # Always bump the key version even when the key is currently absent so an
    # in-flight read whose lock was removed by an earlier invalidation cannot
    # populate stale data on completion.
    _bump_cache_version(key)
    cache._cache.pop(key, None)
    handler = cache._handlers.pop(key, None)
    if handler is not None:
        handler.cancel()
    _cache_locks.pop(key, None)
    return True


def _expire_memory_cache_key(target_cache: BaseCache, key: str) -> None:
    """Timer callback matching ``SimpleMemoryCache`` TTL expiration."""
    target_cache._cache.pop(key, None)
    target_cache._handlers.pop(key, None)


def _store_in_memory_cache(
    target_cache: BaseCache, key: str, value: Any, ttl: Optional[int]
) -> None:
    """Store ``value`` in a fast memory cache without suspending.

    Must run in the event loop, which carries the expiry timer.
    """
    handler = target_cache._handlers.pop(key, None)
    if handler is not None:
        handler.cancel()
    target_cache._cache[key] = value
    if ttl:
        target_cache._handlers[key] = asyncio.get_running_loop().call_later(
            ttl, _expire_memory_cache_key, target_cache, key
        )


def has_cached_instance_of(cls: type) -> bool:
    """Return True when the default in-memory cache holds at least one entry of ``cls``."""
    if _bypass_locked_cache.get() or not _is_fast_memory_cache(cache):
        return False
    raw = cache._cache
    if not raw:
        return False
    return any(isinstance(v, cls) for v in raw.values())


_SINGLE_ARG_KEY_AFFIXES_CACHE: dict[tuple[Any, type], Optional[tuple[str, str]]] = {}


def fast_memory_cache_dict_and_affixes(
    func: Any,
    *,
    arg_type: type = int,
) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[str]]:
    """Return ``(cache._cache, prefix, suffix)`` for single-argument
    ``@locked_cached`` callables backed by the default in-memory cache.

    Callers can perform ``fast_dict.get(f"{prefix}{arg}{suffix}")`` in tight
    loops without rebuilding cache keys via ``inspect.signature`` on every item.
    Returns ``(None, None, None)`` when bypass is active, a custom cache key
    builder is configured, or a non-memory backend is active.
    """
    if _bypass_locked_cache.get():
        return None, None, None
    target_cache = getattr(func, "cache", None)
    if (
        not _is_fast_memory_cache(target_cache)
        or getattr(func, "cache_key", None) is not None
    ):
        return None, None, None
    cache_slot = (func, arg_type)
    affixes = _SINGLE_ARG_KEY_AFFIXES_CACHE.get(cache_slot)
    if affixes is None and cache_slot not in _SINGLE_ARG_KEY_AFFIXES_CACHE:
        try:
            if arg_type is str:
                s0, s1 = "__k0__", "__k1__"
                k0 = build_cache_key(func, s0)
                k1 = build_cache_key(func, s1)
                idx = k0.rfind(s0)
                if idx >= 0:
                    prefix, suffix = k0[:idx], k0[idx + len(s0) :]
                    affixes = (
                        (prefix, suffix) if k1 == f"{prefix}{s1}{suffix}" else None
                    )
            else:
                k0 = build_cache_key(func, 0)
                k1 = build_cache_key(func, 1)
                idx = k0.rfind("0")
                if idx >= 0:
                    prefix, suffix = k0[:idx], k0[idx + 1 :]
                    affixes = (prefix, suffix) if k1 == f"{prefix}1{suffix}" else None
        except Exception:
            affixes = None
        if len(_SINGLE_ARG_KEY_AFFIXES_CACHE) >= 256:
            _SINGLE_ARG_KEY_AFFIXES_CACHE.clear()
        _SINGLE_ARG_KEY_AFFIXES_CACHE[cache_slot] = affixes
    if affixes is None:
        return None, None, None
    return target_cache._cache, affixes[0], affixes[1]


def get_cache_by_key_sync(func=None, *args, **kwargs) -> Any:
    """Synchronously read a warm entry from the default in-memory cache.

    Returns ``None`` on a cache miss, when cache bypass is active, or when a
    non-memory cache backend is active.
    """
    if _bypass_locked_cache.get() or not _is_fast_memory_cache(cache):
        return None
    key = kwargs.pop("_key", None)
    if key is None:
        if func is None:
            raise ValueError("Either func or key must be provided")
        if getattr(func, "cache", None) is not cache:
            return None
        key = build_cache_key(func, *args, **kwargs)
    return cache._cache.get(key)


def set_cache_by_key_sync(
    func=None, *args, value: Any, ttl: Optional[int] = None, **kwargs
) -> bool:
    """Synchronously update the default in-memory cache from ``after_commit``.

    Returns True when the default ``SimpleMemoryCache`` was updated in place;
    returns False for custom cache backends or when no event loop is running so
    the caller can fall back to invalidation.
    """
    if not _is_fast_memory_cache(cache):
        return False
    key = kwargs.pop("_key", None)
    if key is None:
        if func is None:
            raise ValueError("Either func or key must be provided")
        key = build_cache_key(func, *args, **kwargs)
    if ttl is None:
        ttl = envs.SERVER_CACHE_TTL_SECONDS
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    _bump_cache_version(key)
    _store_in_memory_cache(cache, key, value, ttl)
    return True


def invalidate_cache_by_key_sync(
    func=None, *args, sync_coordinator: bool = True, **kwargs
) -> None:
    """Evict a cache entry from synchronous SQLAlchemy ``after_commit`` hooks.

    Eviction is synchronous for the default in-memory cache so readers after
    ``commit()`` never observe stale local state; other cache backends fall
    back to an async task, and HA coordinator broadcast is scheduled async.
    """
    key = kwargs.pop("_key", None)
    if key is None:
        if func is None:
            raise ValueError("Either func or key must be provided")
        key = build_cache_key(func, *args, **kwargs)
    if _fast_delete_memory_cache_key(key):
        if sync_coordinator and _coordinator is not None:
            _spawn_cache_task(_broadcast_invalidation(key))
        return
    _bump_cache_version(key)
    _spawn_cache_task(delete_cache_by_key(_key=key, sync_coordinator=sync_coordinator))


def evict_cached_all(model_class: type) -> None:
    """Drop this server's ``cached_all`` snapshot of ``model_class`` at once.

    ``ActiveRecordMixin.subscribe`` opens a watch with that snapshot and follows
    it with live events. Whoever delivers an event therefore evicts first: a
    subscriber that comes too late for the event must not be handed the rows
    from before it, since nothing would ever correct them. Other servers evict
    theirs when the event reaches them, so nothing is broadcast here.
    """
    invalidate_cache_by_key_sync(
        _key=class_key("cached_all")(None, model_class), sync_coordinator=False
    )


async def set_cache_by_key(key: str, value: Any, ttl: Optional[int] = None):
    """Write ``value`` to the in-memory cache.

    A TTL is required in practice — the underlying aiocache memory backend
    only schedules expiration when ``ttl`` is truthy, so calling without one
    leaves the entry in the dict forever. ModelUsageService.update goes
    through this function on every chat completion with a per-(date,
    model, user, access_key) cache key, so an unbounded backend turns a
    high-cardinality key space (rotated API keys) into a permanent leak.
    Default to ``SERVER_CACHE_TTL_SECONDS`` so inactive entries roll off
    naturally; active ones get refreshed on every update.
    """
    if ttl is None:
        ttl = envs.SERVER_CACHE_TTL_SECONDS
    logger.trace("Set cache entry")
    _bump_cache_version(key)
    await cache.set(key, value, ttl=ttl)


def class_key(suffix: str):
    """Generate a cache key builder for class methods.

    Usage:
        @locked_cached(key=class_key("all_cached"))
        async def cached_all(cls, session, ...):
            ...

    The generated key will be "{ClassName}.{suffix}", e.g., "Worker.all_cached"
    """

    # FIXME: The kwargs should be taken into account for more fine-grained cache keys,
    # but for now we just use the class name and suffix for simplicity.
    # Using kwargs as key causes https://github.com/gpustack/gpustack/issues/4813.
    def builder(f, *args, **kwargs):
        cls = args[0]  # First arg is cls for classmethod
        return f"{cls.__name__}.{suffix}"

    return builder


_bypass_locked_cache = ContextVar("bypass_locked_cache", default=False)


@contextmanager
def bypass_locked_cache() -> Iterator[None]:
    """Read fresh data without reading or populating the process-local cache."""
    token = _bypass_locked_cache.set(True)
    try:
        yield
    finally:
        _bypass_locked_cache.reset(token)


_CACHE_TTL_JITTER_MIN_SECONDS = 60
_CACHE_TTL_JITTER_MIN_RATIO = 0.8


def _jittered_ttl(ttl: Optional[Union[int, float]]) -> Optional[Union[int, float]]:
    """Spread long-lived cache expirations below ``ttl`` so bulk-populated
    entries do not expire together in a thundering herd."""
    if isinstance(ttl, (int, float)) and ttl >= _CACHE_TTL_JITTER_MIN_SECONDS:
        return max(
            1, int(round(ttl * random.uniform(_CACHE_TTL_JITTER_MIN_RATIO, 1.0)))
        )
    return ttl


class locked_cached:
    def __init__(
        self,
        ttl: Union[int, Callable[[], int]] = envs.SERVER_CACHE_TTL_SECONDS,
        cache: BaseCache = cache,
        key: str = None,
        *,
        negative_ttl: Optional[int] = None,
        negative_maxsize: int = 4096,
    ):
        self.cache = cache
        self.ttl = ttl
        self.key = key
        self._is_fast_memory_cache = _is_fast_memory_cache(cache)
        self._neg_cache: Optional[NegativeCache] = None
        if negative_ttl is not None and negative_ttl > 0:
            self._neg_cache = NegativeCache(maxsize=negative_maxsize, ttl=negative_ttl)
            _registered_negative_caches.append(self._neg_cache)

    def __call__(self, f):
        @functools.wraps(f)
        async def wrapper(*args, **kwargs):
            return await self.decorator(f, *args, **kwargs)

        wrapper.cache = self.cache
        wrapper.cache_key = self.key
        wrapper.negative_cache = self._neg_cache
        return wrapper

    async def get_from_cache(self, key: str):
        if self._is_fast_memory_cache:
            return self.cache._cache.get(key)
        return await self.cache.get(key)

    async def set_in_cache(self, key: str, value: Any):
        ttl = self.ttl() if callable(self.ttl) else self.ttl
        ttl = _jittered_ttl(ttl)
        if self._is_fast_memory_cache:
            # Without a suspension, which ``cache.set`` may have (its timeout
            # runs it as a task on Python 3.11). The caller has just checked
            # that the value is still current, and an eviction in between
            # would be undone by the store.
            _store_in_memory_cache(self.cache, key, value, ttl)
            return
        await self.cache.set(key, value, ttl=ttl)

    async def decorator(self, f, *args, **kwargs):
        if _bypass_locked_cache.get():
            return await f(*args, **kwargs)
        if self.key is not None:
            key = self.key(f, *args, **kwargs) if callable(self.key) else self.key
        else:
            # no self arg
            key = build_cache_key(f, *args[1:], **kwargs)
        use_fast = (
            self._is_fast_memory_cache
            and type(self).get_from_cache is locked_cached.get_from_cache
        )
        value = (
            self.cache._cache.get(key) if use_fast else await self.get_from_cache(key)
        )
        if value is not None:
            return value
        if self._neg_cache is not None and key in self._neg_cache:
            return None

        lock = _cache_locks.setdefault(key, asyncio.Lock())

        async with lock:
            value = (
                self.cache._cache.get(key)
                if use_fast
                else await self.get_from_cache(key)
            )
            if value is not None:
                return value
            if self._neg_cache is not None and key in self._neg_cache:
                return None

            logger.trace(
                "cache miss for %s", getattr(f, "__qualname__", type(f).__name__)
            )
            version_before = _cache_versions.get(key, 0)
            neg_generation = (
                self._neg_cache.generation if self._neg_cache is not None else 0
            )
            result = await f(*args, **kwargs)
            if _cache_versions.get(key, 0) == version_before:
                if result is not None:
                    if self._neg_cache is not None:
                        self._neg_cache.pop(key, None)
                    await self.set_in_cache(key, result)
                elif (
                    self._neg_cache is not None
                    and self._neg_cache.generation == neg_generation
                ):
                    self._neg_cache[key] = True

        return result


@locked_cached()
async def evaluation_defaults_revision() -> str:
    """Identify the catalog and backend definitions used to prepare evaluation defaults.

    Invalidating this key on a write also retires results computed concurrently
    from the old defaults, even if their evaluation finishes after the write.
    """
    return uuid4().hex
