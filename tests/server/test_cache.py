import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiocache import Cache

from gpustack.logging import TRACE_LEVEL, setup_logging
from gpustack.server import cache as cache_module
from gpustack.server.cache import (
    build_cache_key,
    bypass_locked_cache,
    delete_cache_by_key,
    locked_cached,
    class_key,
    cache as global_cache,
)

setup_logging()


def make_cache():
    return Cache(Cache.MEMORY)


# ---------------------------------------------------------------------------
# build_cache_key
# ---------------------------------------------------------------------------


class TestBuildCacheKey:
    def test_positional_and_keyword_produce_same_key(self):
        async def my_func(name: str):
            pass

        assert build_cache_key(my_func, "foo") == build_cache_key(my_func, name="foo")

    def test_different_args_produce_different_keys(self):
        async def my_func(name: str):
            pass

        assert build_cache_key(my_func, "foo") != build_cache_key(my_func, "bar")

    def test_multiple_params_all_equivalent_forms(self):
        async def my_func(a: int, b: str):
            pass

        key_all_pos = build_cache_key(my_func, 1, "x")
        key_all_kw = build_cache_key(my_func, a=1, b="x")
        key_mixed = build_cache_key(my_func, 1, b="x")
        assert key_all_pos == key_all_kw == key_mixed

    def test_key_includes_function_qualname(self):
        async def my_func(x: int):
            pass

        assert "my_func" in build_cache_key(my_func, 42)

    def test_default_args_treated_as_explicit(self):
        async def my_func(x: int, y: int = 10):
            pass

        assert build_cache_key(my_func, 1) == build_cache_key(my_func, 1, 10)

    def test_unbound_method_strips_self(self):
        """Unbound method (with self in sig) called without self arg produces
        same key as bound method called with same arg."""

        class MyService:
            async def fetch(self, name: str):
                pass

        svc = MyService()
        key_unbound = build_cache_key(MyService.fetch, "foo")
        key_bound = build_cache_key(svc.fetch, "foo")
        assert key_unbound == key_bound

    def test_kwarg_ordering_is_stable(self):
        """Keys are stable regardless of the order keyword arguments are passed,
        because bound.arguments follows declaration order not caller order."""

        async def my_func(_a: int, _b: str, _c: float):
            pass

        key1 = build_cache_key(my_func, _a=1, _b="x", _c=3.0)
        key2 = build_cache_key(my_func, _c=3.0, _a=1, _b="x")
        key3 = build_cache_key(my_func, _b="x", _c=3.0, _a=1)
        assert key1 == key2 == key3

    def test_fallback_for_signature_mismatch(self):
        """When args don't match the function signature (e.g. manual key construction
        with extra args), fall back to old-style string concatenation without crashing.
        This covers the pre-existing ModelUsageService.update() call pattern."""

        async def my_func(_fields: dict):
            pass

        # Passing 3 args to a 1-param function triggers the fallback
        key = build_cache_key(my_func, 1, 2, 3)
        assert "my_func" in key

    def test_fallback_kwargs_are_sorted(self):
        """Fallback path (signature mismatch) sorts kwargs for stable keys."""

        async def my_func(_fields: dict):
            pass

        # Wrong kwarg names trigger the fallback; order should not matter
        key1 = build_cache_key(my_func, z=3, a=1, m=2)
        key2 = build_cache_key(my_func, a=1, m=2, z=3)
        assert key1 == key2


# ---------------------------------------------------------------------------
# locked_cached decorator
# ---------------------------------------------------------------------------


class TestLockedCached:
    @pytest.mark.asyncio
    async def test_bypass_is_task_local_and_restores_cache_after_failure(self):
        class Service:
            @locked_cached(cache=make_cache())
            async def fetch(self):
                return value

        service = Service()
        value = "cached"
        assert await service.fetch() == "cached"
        value = "live"
        other = asyncio.create_task(service.fetch())
        with pytest.raises(RuntimeError, match="policy failed"):
            with bypass_locked_cache():
                assert await other == "cached"
                assert await service.fetch() == "live"
                raise RuntimeError("policy failed")
        assert await service.fetch() == "cached"

    @pytest.mark.asyncio
    async def test_result_is_cached_on_second_call(self):
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        r1 = await svc.fetch("foo")
        r2 = await svc.fetch("foo")

        assert r1 == r2 == "result-foo"
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_different_args_have_separate_cache_entries(self):
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        await svc.fetch("foo")
        await svc.fetch("bar")

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_none_result_is_not_cached(self):
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return None

        svc = MyService()
        await svc.fetch("foo")
        await svc.fetch("foo")

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_positional_and_keyword_hit_same_cache_entry(self):
        """Regression: before the inspect.signature fix, keyword-arg calls generated
        a different cache key than positional-arg calls, so cache was never reused."""
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        r1 = await svc.fetch("foo")
        r2 = await svc.fetch(name="foo")

        assert r1 == r2
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_cache_key_matches_delete_cache_by_key(self):
        """Regression: deleting via positional arg must invalidate an entry that was
        populated via keyword arg (the bug in token.py before fix-5168)."""
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        await svc.fetch(name="foo")
        assert call_count == 1

        # Simulate what services.py update()/delete() does: positional arg, bound method
        key = build_cache_key(svc.fetch, "foo")
        await test_cache.delete(key)

        await svc.fetch(name="foo")
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_delete_cache_by_key_invalidates_entry(self):
        """delete_cache_by_key correctly evicts a cached result (uses global cache)."""
        call_count = 0

        class MyService:
            @locked_cached()
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        await svc.fetch("foo")
        assert call_count == 1

        await delete_cache_by_key(svc.fetch, "foo")

        await svc.fetch("foo")
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_delete_cache_by_key_positional_invalidates_keyword_call(self):
        """delete_cache_by_key with positional args invalidates entry cached via
        keyword args (the actual bug scenario in services.py update/delete)."""
        call_count = 0

        class MyService:
            @locked_cached()
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        await svc.fetch(name="foo")
        assert call_count == 1

        await delete_cache_by_key(svc.fetch, "foo")

        await svc.fetch(name="foo")
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_concurrent_calls_execute_function_once(self):
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                await asyncio.sleep(0.05)
                return f"result-{name}"

        svc = MyService()
        results = await asyncio.gather(*[svc.fetch("foo") for _ in range(5)])

        assert all(r == "result-foo" for r in results)
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_custom_static_key(self):
        call_count = 0
        test_cache = make_cache()

        class MyService:
            @locked_cached(cache=test_cache, key="fixed-key")
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        await svc.fetch("foo")
        await svc.fetch("bar")  # different arg, same fixed key → cache hit

        assert call_count == 1

    @pytest.mark.asyncio
    async def test_custom_callable_key(self):
        call_count = 0
        test_cache = make_cache()

        def my_key(f, *args, **kwargs):
            return f"custom:{args[1]}"  # args[0] is self

        class MyService:
            @locked_cached(cache=test_cache, key=my_key)
            async def fetch(self, name: str):
                nonlocal call_count
                call_count += 1
                return f"result-{name}"

        svc = MyService()
        r1 = await svc.fetch("foo")
        r2 = await svc.fetch("foo")

        assert r1 == r2
        assert call_count == 1


# ---------------------------------------------------------------------------
# class_key helper
# ---------------------------------------------------------------------------


class TestClassKey:
    def test_key_format_is_classname_dot_suffix(self):
        async def dummy():
            pass

        kb = class_key("all_cached")

        class MyModel:
            pass

        assert kb(dummy, MyModel) == "MyModel.all_cached"

    def test_different_classes_produce_different_keys(self):
        async def dummy():
            pass

        kb = class_key("all_cached")

        class A:
            pass

        class B:
            pass

        assert kb(dummy, A) != kb(dummy, B)


# ---------------------------------------------------------------------------
# delete_cache_by_key
# ---------------------------------------------------------------------------


class TestDeleteCacheByKey:
    @pytest.mark.asyncio
    async def test_delete_by_explicit_key(self):
        await global_cache.set("my-key", "my-value")
        assert await global_cache.get("my-key") == "my-value"

        await delete_cache_by_key(_key="my-key")

        assert await global_cache.get("my-key") is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_key_is_safe(self):
        await delete_cache_by_key(_key="nonexistent-key")

    @pytest.mark.asyncio
    async def test_raises_if_neither_func_nor_key(self):
        with pytest.raises(ValueError):
            await delete_cache_by_key()

    @pytest.mark.asyncio
    async def test_delete_by_func_and_args(self):
        call_count = 0

        class MyService:
            @locked_cached()
            async def lookup(self, item_id: int):
                nonlocal call_count
                call_count += 1
                return f"item-{item_id}"

        svc = MyService()
        await svc.lookup(42)
        assert call_count == 1

        await delete_cache_by_key(svc.lookup, 42)
        await svc.lookup(42)
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_delete_only_removes_matching_key(self):
        call_count = {"a": 0, "b": 0}

        class MyService:
            @locked_cached()
            async def lookup(self, name: str):
                call_count[name] += 1
                return f"result-{name}"

        svc = MyService()
        await svc.lookup("a")
        await svc.lookup("b")

        await delete_cache_by_key(svc.lookup, "a")

        await svc.lookup("a")
        await svc.lookup("b")

        assert call_count["a"] == 2
        assert call_count["b"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalidation", ["local", "remote", "broadcast", "broadcast-error"]
)
async def test_cache_logs_do_not_expose_keys(monkeypatch, caplog, invalidation):
    credential = "sensitive-cache-credential"
    key = f"APIKeyService.get_by_access_key('{credential}',)"
    coordinator = MagicMock()
    coordinator.publish = AsyncMock()
    if invalidation == "broadcast-error":
        coordinator.publish.side_effect = RuntimeError(f"Cannot publish {key}")
    monkeypatch.setattr(cache_module, "_coordinator", coordinator)
    caplog.set_level(TRACE_LEVEL, logger=cache_module.__name__)

    await global_cache.clear()
    try:
        await cache_module.set_cache_by_key(key, "cached-value")
        assert await global_cache.get(key) == "cached-value"

        if invalidation == "remote":
            await cache_module._local_delete_cache(key)
        else:
            await delete_cache_by_key(
                _key=key, sync_coordinator=invalidation != "local"
            )
        assert await global_cache.get(key) is None
        if invalidation.startswith("broadcast"):
            coordinator.publish.assert_awaited_once()
            channel, event = coordinator.publish.await_args.args
            assert channel == "cache"
            assert event.data == {"key": key}
        else:
            coordinator.publish.assert_not_awaited()
    finally:
        await global_cache.clear()

    assert caplog.records
    assert credential not in caplog.text
    assert key not in caplog.text


@pytest.mark.asyncio
async def test_invalidate_cache_by_key_sync_evicts_and_broadcasts(monkeypatch):
    coordinator = MagicMock()
    coordinator.publish = AsyncMock()
    monkeypatch.setattr(cache_module, "_coordinator", coordinator)

    await global_cache.clear()
    try:
        key = "ClusterService.get_by_id(7,)"
        await cache_module.set_cache_by_key(key, "cached-cluster", ttl=60)
        assert await global_cache.get(key) == "cached-cluster"

        cache_module.invalidate_cache_by_key_sync(_key=key, sync_coordinator=True)
        # Check immediate eviction and task registration before yielding.
        # Awaiting cache.get() can let the broadcast finish and unregister.
        assert key not in global_cache._cache
        assert len(cache_module._pending_tasks) == 1
        await asyncio.gather(*list(cache_module._pending_tasks))
        await asyncio.sleep(0)
        assert not cache_module._pending_tasks
        coordinator.publish.assert_awaited_once()
    finally:
        await global_cache.clear()


@pytest.mark.asyncio
async def test_post_commit_hook_failure_does_not_skip_event_bus_publish(monkeypatch):
    from types import SimpleNamespace
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import EventType

    published = []

    async def fake_publish(topic, event):
        published.append((topic, event.id))

    called_after = []

    def boom(_event):
        raise RuntimeError("hook failure")

    def after(event):
        called_after.append(event.id)

    monkeypatch.setattr(ar.event_bus, "publish", fake_publish)
    monkeypatch.setitem(ar._POST_COMMIT_HOOKS, "hook_test_topic", [boom, after])

    pending = ar.CommitEvent(
        "hook_test_topic", EventType.UPDATED, SimpleNamespace(id=5)
    )
    fake_session = SimpleNamespace(
        get_nested_transaction=lambda: None,
        info={"pending_events": [pending]},
    )
    ar.send_post_commit_events(fake_session)
    await asyncio.sleep(0)

    assert called_after == [5]
    assert published == [("hook_test_topic", 5)]


def test_build_cache_key_matches_default_arg_arities():
    class MyService:
        async def fetch(self, a: int, b: int = 1):
            return a + b

    svc = MyService()
    k_default = cache_module.build_cache_key(svc.fetch, 10)
    k_pos = cache_module.build_cache_key(svc.fetch, 10, 1)
    k_kw = cache_module.build_cache_key(svc.fetch, 10, b=1)
    assert k_default == k_pos == k_kw


@pytest.mark.asyncio
async def test_simple_memory_cache_uses_eager_ttl_handlers():
    """The direct ``_cache`` fast path assumes aiocache expires entries eagerly
    via scheduled ``_handlers`` rather than lazily inside ``get()``."""
    test_cache = make_cache()
    assert cache_module._is_fast_memory_cache(test_cache)
    await test_cache.set("ttl-probe", "ok", ttl=60)
    try:
        assert "ttl-probe" in test_cache._handlers
        assert test_cache._cache.get("ttl-probe") == "ok"
    finally:
        await test_cache.clear()


@pytest.mark.asyncio
async def test_cluster_post_commit_hook_invalidates_cached_cluster(monkeypatch):
    from types import SimpleNamespace
    from gpustack.mixins.active_record import CommitEvent, send_post_commit_events
    from gpustack.server.bus import EventType
    from gpustack.server.services import ClusterService

    coordinator = MagicMock()
    coordinator.publish = AsyncMock()
    monkeypatch.setattr(cache_module, "_coordinator", coordinator)
    await global_cache.clear()
    try:
        key = cache_module.build_cache_key(ClusterService.get_by_id, 11)
        await cache_module.set_cache_by_key(key, SimpleNamespace(id=11, name="old"))
        assert await global_cache.get(key) is not None

        pending = CommitEvent("cluster", EventType.UPDATED, SimpleNamespace(id=11))
        fake_session = SimpleNamespace(
            get_nested_transaction=lambda: None,
            info={"pending_events": [pending]},
        )
        send_post_commit_events(fake_session)

        assert await global_cache.get(key) is None
        await asyncio.sleep(0)
        coordinator.publish.assert_awaited()
    finally:
        await global_cache.clear()


@pytest.mark.asyncio
async def test_worker_post_commit_hook_evicts_cached_worker():
    from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus
    from gpustack.server.bus import Event, EventType
    from gpustack.server.services import (
        WorkerService,
        _invalidate_worker_cache_on_commit,
        get_worker_commit_gen,
    )

    await global_cache.clear()
    try:
        key = cache_module.build_cache_key(WorkerService.get_by_id, 42)
        worker = Worker(
            id=42,
            name="w-42",
            hostname="w-42",
            ip="10.0.0.42",
            ifname="eth0",
            port=10150,
            worker_uuid="uuid-42",
            cluster_id=1,
            state=WorkerStateEnum.READY,
            status=WorkerStatus(),
        )
        await cache_module.set_cache_by_key(key, worker, ttl=30)
        assert await global_cache.get(key) is worker
        gen_before = get_worker_commit_gen(42)

        _invalidate_worker_cache_on_commit(
            Event(type=EventType.UPDATED, data=worker, id=42)
        )
        assert await global_cache.get(key) is None
        assert get_worker_commit_gen(42) == gen_before + 1
    finally:
        await global_cache.clear()


@pytest.mark.asyncio
async def test_locked_cached_skips_store_when_invalidated_during_fetch():
    """An in-flight cache miss must not write back a stale snapshot after a
    concurrent invalidation or write-through updates the same key."""
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    class MyService:
        @locked_cached()
        async def fetch(self, item_id: int):
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await release.wait()
                return "stale"
            return "fresh"

    svc = MyService()
    await global_cache.clear()
    try:
        task = asyncio.create_task(svc.fetch(7))
        await started.wait()
        await delete_cache_by_key(svc.fetch, 7, sync_coordinator=False)
        release.set()

        assert await task == "stale"
        key = cache_module.build_cache_key(svc.fetch, 7)
        assert await global_cache.get(key) is None
        assert await svc.fetch(7) == "fresh"
        assert calls == 2
    finally:
        await global_cache.clear()


def test_is_distributed_cache_enabled(monkeypatch):
    from types import SimpleNamespace
    from gpustack.server.coordinator.local import LocalCoordinator

    monkeypatch.setattr(cache_module, "_coordinator", None)
    assert cache_module.is_distributed_cache_enabled() is False

    monkeypatch.setattr(cache_module, "_coordinator", LocalCoordinator())
    assert cache_module.is_distributed_cache_enabled() is False

    monkeypatch.setattr(
        cache_module, "_coordinator", SimpleNamespace(is_distributed=True)
    )
    assert cache_module.is_distributed_cache_enabled() is True
