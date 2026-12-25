import asyncio
import contextlib
import json
import logging
import os
import random
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Union, Awaitable

import httpx
from gpustack import envs
from gpustack.api.exceptions import (
    raise_if_response_error,
    async_raise_if_response_error,
    ServiceUnavailableException,
)
from gpustack.server.bus import Event, EventType
from gpustack.schemas import *
from gpustack.schemas.common import Pagination
from gpustack.utils.task import watch_reconnect_delay
from gpustack.utils.watch_metrics import record_watch_rotation

from .generated_http_client import HTTPClient

logger = logging.getLogger(__name__)

_WATCH_REPLAY_END_HEADER = "X-GPUStack-Watch-Replay-End"
_WATCH_REPLAY_END_TYPE = "REPLAY_END"
_WATCH_READ_TIMEOUT_SECONDS = 45
# A replacement stream that does not reach its replay-end marker in this
# window is treated as a failed rotation (e.g. the peer is an older server
# that never emits the marker). The old stream stays untouched.
_WATCH_REPLAY_END_TIMEOUT_SECONDS = 60
_WATCH_AGE_JITTER = (0.8, 1.2)


def _rotation_delay_seconds(max_age: float) -> Optional[float]:
    """Return the jittered lifetime of one watch stream, or None if disabled."""
    if max_age <= 0:
        return None
    return max_age * random.uniform(*_WATCH_AGE_JITTER)


class _WatchStream:
    """One open watch HTTP stream plus its line iterator."""

    __slots__ = ("_context", "lines", "opened_at", "response")

    def __init__(self, context, response, opened_at: float):
        self._context = context
        self.response = response
        self.lines = response.aiter_lines()
        self.opened_at = opened_at

    async def aclose(self) -> None:
        context, self._context = self._context, None
        if context is not None:
            await context.__aexit__(None, None, None)


class _WatchRotationError(Exception):
    """A replacement stream failed before reaching its replay-end marker."""

    def __init__(self, replay_count: int, cause: BaseException):
        super().__init__(str(cause))
        self.replay_count = replay_count
        self.cause = cause


class CacheServiceInstanceClient:
    def __init__(self, client: HTTPClient, enable_cache: bool = True):
        self._client = client
        self._url = "/cache-service-instances"
        self._resource_name = "cache-service-instances"
        self._enable_cache = enable_cache
        self._cache: Dict[int, CacheServiceInstancePublic] = {}
        self._cache_lock = threading.Lock()
        self._watch_started = False
        self._initial_sync_logged = False
        self._rotation_retry_delay = 0.0

    def list(
        self, params: Dict[str, Any] = None, use_cache: bool = True
    ) -> CacheServiceInstancesPublic:
        """
        List resources.

        Args:
            params: Query parameters for filtering
            use_cache: Whether to use cache. Defaults to True (use cache if available).
                      Automatically falls back to API if cache watch is not running.
                      Note: If 'page' or 'perPage' params are provided, always calls API.

        Returns:
            List of resources
        """
        # Determine if we should use cache
        # Don't use cache if pagination params are provided
        pagination_params = {"page", "perPage"} if params else set()
        has_pagination = any(k in pagination_params for k in (params or {}))

        if use_cache and self._enable_cache and not has_pagination:
            cached = self._list_from_cache(params)
            if cached is not None:
                return cached
            # Cache was eligible but not authoritative (watch not started /
            # mid-reconnect). The caller expects the full set the cache would
            # have returned, so fetch unpaginated -- otherwise the server's
            # default perPage=100 silently truncates this fallback.
            logger.debug(
                "cache-service-instances cache not authoritative; "
                "fetching unpaginated from API"
            )
            params = {**(params or {}), "page": -1}

        # Fall back to API call
        response = self._client.get_httpx_client().get(self._url, params=params)
        raise_if_response_error(response)

        return CacheServiceInstancesPublic.model_validate(response.json())

    def _list_from_cache(
        self, params: Dict[str, Any] = None
    ) -> Optional[CacheServiceInstancesPublic]:
        """
        Snapshot the cache atomically with the _watch_started check.

        Returns None if the watch cache is not currently authoritative —
        caller should fall back to a direct API call.
        """
        # Atomically check _watch_started and snapshot the items so that
        # awatch's teardown (which flips _watch_started=False and clears
        # the cache under the same lock) can never leave us reading an
        # empty cache while still believing it's authoritative.
        with self._cache_lock:
            if not self._watch_started:
                return None
            all_items = list(self._cache.values())

        # Apply filters if params provided
        if params:
            filtered_items = []
            for item in all_items:
                match = True
                for key, value in params.items():
                    # Skip non-filter params like 'watch'
                    if key == 'watch':
                        continue
                    # Convert attribute to string for comparison
                    attr_value = getattr(item, key, None)
                    if attr_value is not None and str(attr_value) != str(value):
                        match = False
                        break
                if match:
                    filtered_items.append(item)
            all_items = filtered_items

        # Return in the same format as the original list()
        total = len(all_items)

        # Create pagination info for PaginatedList types
        pagination = Pagination(
            page=1,
            perPage=total if total > 0 else 100,
            total=total,
            totalPage=1 if total > 0 else 0,
        )

        return CacheServiceInstancesPublic(
            items=all_items, total=total, pagination=pagination
        )

    async def _update_cache_from_event(
        self,
        event: Event,
        cache: Optional[Dict[int, CacheServiceInstancePublic]] = None,
    ):
        """Update a cache based on a received event.

        Runs on the awatch event loop. Network I/O uses the async httpx
        client and happens outside the cache lock, so concurrent readers
        (list/get) are never blocked waiting on HTTP. ``cache`` defaults to
        the live cache; a rotation passes its private replacement cache so
        the replay never becomes visible before the swap.
        """
        if not self._enable_cache:
            return

        target = self._cache if cache is None else cache
        try:
            # Server only emits ID-only events for DELETED (when its own
            # enrichment cache misses on a row that's already gone from DB).
            # CREATED/UPDATED are always enriched server-side or dropped, so
            # we only handle the DELETED case here.
            is_id_only_delete = (
                event.type == EventType.DELETED
                and isinstance(event.data, dict)
                and event.id is not None
                and set(event.data.keys()) == {"id"}
            )
            if is_id_only_delete:
                with self._cache_lock:
                    item = target.pop(event.id, None)
                if item is not None:
                    # Enrich so downstream callbacks (e.g. ServeManager) see
                    # a validated object instead of {"id": ...}.
                    event.data = item
                logger.debug(f"Cache: removed cacheserviceinstance {event.id}")
                return

            item = CacheServiceInstancePublic.model_validate(event.data)
            if not hasattr(item, 'id'):
                return

            with self._cache_lock:
                if event.type == EventType.DELETED:
                    target.pop(item.id, None)
                    logger.debug(f"Cache: removed cacheserviceinstance {item.id}")
                else:  # CREATED or UPDATED
                    target[item.id] = item
                    logger.trace(f"Cache: updated cacheserviceinstance {item.id}")
        except Exception as e:
            logger.error(
                f"Failed to update cache-service-instances cache from event: {e}"
            )

    def watch(
        self,
        callback: Optional[Callable[[Event], None]] = None,
        stop_condition: Optional[Callable[[Event], bool]] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        if params is None:
            params = {}
        params["watch"] = "true"

        if stop_condition is None:
            stop_condition = lambda event: False

        with self._client.get_httpx_client().stream(
            "GET", self._url, params=params, timeout=None
        ) as response:
            raise_if_response_error(response)
            for line in response.iter_lines():
                if line:
                    event_data = json.loads(line)
                    event = Event(**event_data)
                    if callback:
                        callback(event)
                    if stop_condition(event):
                        break

    async def _open_watch_stream(
        self, params: Dict[str, Any], mark_replay_end: bool
    ) -> _WatchStream:
        """Open one watch stream, optionally asking for the replay-end marker."""
        headers = {_WATCH_REPLAY_END_HEADER: "1"} if mark_replay_end else None
        context = self._client.get_async_httpx_client().stream(
            "GET",
            self._url,
            params=params,
            headers=headers,
            timeout=httpx.Timeout(connect=10, read=None, write=10, pool=10),
        )
        response = await context.__aenter__()
        try:
            await async_raise_if_response_error(response)
        except BaseException:
            with contextlib.suppress(Exception):
                await context.__aexit__(*sys.exc_info())
            raise
        return _WatchStream(context, response, time.monotonic())

    async def _connect_rotated_stream(self, params: Dict[str, Any]):
        """Open a replacement stream and buffer its replay.

        Returns ``(stream, new_cache, replay_count)`` once the server's
        replay-end marker arrives. The stream stays open; the caller swaps the
        cache and keeps reading from it. Any failure closes the replacement
        and raises :class:`_WatchRotationError`, leaving the old stream alone.
        """
        new_cache = {} if self._enable_cache else None
        stream: Optional[_WatchStream] = None
        replay_count = 0
        try:
            stream = await self._open_watch_stream(params, mark_replay_end=True)
            while True:
                line = await asyncio.wait_for(
                    stream.lines.__anext__(),
                    timeout=_WATCH_REPLAY_END_TIMEOUT_SECONDS,
                )
                if not line:
                    continue
                event_data = json.loads(line)
                if event_data.get("type") == _WATCH_REPLAY_END_TYPE:
                    return stream, new_cache, replay_count
                event = Event(**event_data)
                if self._enable_cache:
                    await self._update_cache_from_event(event, cache=new_cache)
                replay_count += 1
        except asyncio.CancelledError:
            if stream is not None:
                await stream.aclose()
            raise
        except Exception as exc:
            if stream is not None:
                await stream.aclose()
            raise _WatchRotationError(replay_count, exc) from exc

    async def _handle_watch_event(self, event: Event, callback, stop_condition):
        """Apply one live event to the cache and dispatch it to the callback.

        Returns True when ``stop_condition`` asks the watch to stop.
        """
        if self._enable_cache:
            await self._update_cache_from_event(event)

            # Log cache size after initial events (approximately)
            if not self._initial_sync_logged and event.type == EventType.CREATED:
                with self._cache_lock:
                    cache_size = len(self._cache)
                if cache_size > 0:
                    self._initial_sync_logged = True
                    logger.debug(
                        f"cache-service-instances cache populated with {cache_size} items"
                    )

        # Skip the callback if the event is still ID-only after cache update
        # (e.g. DELETED for an item this client never saw). Subscribers like
        # ServeManager call model_validate(event.data) and would otherwise
        # fail; also they can't act without the full object.
        if (
            isinstance(event.data, dict)
            and event.id is not None
            and set(event.data.keys()) == {"id"}
        ):
            logger.debug(
                f"Skipping callback for ID-only {event.type} event on cache-service-instances {event.id}"
            )
        elif callback:
            if asyncio.iscoroutinefunction(callback):
                await callback(event)
            else:
                callback(event)
        return stop_condition(event)

    async def _handle_watch_line(self, line: str, callback, stop_condition):
        """Parse one wire line and apply it; returns True to stop the watch."""
        event_data = json.loads(line)
        if event_data.get("type") == _WATCH_REPLAY_END_TYPE:
            # Only a replacement stream asks for this marker. If one reaches
            # the current stream it is stream framing, not a row event, and
            # must not touch the cache or the callback.
            return False
        return await self._handle_watch_event(
            Event(**event_data), callback, stop_condition
        )

    @staticmethod
    def _rotation_due(rotation_at, rotation_task, now: float) -> bool:
        return rotation_at is not None and rotation_task is None and now >= rotation_at

    @staticmethod
    def _wait_timeout(read_deadline: float, rotation_at, rotation_task) -> float:
        if rotation_task is not None:
            # The old stream keeps being read, but the replacement's marker
            # timeout is the outer bound while it connects: a silent old
            # stream must not abort a rotation that is still making progress.
            return _WATCH_REPLAY_END_TIMEOUT_SECONDS + 1.0
        timeout = max(0.0, read_deadline - time.monotonic())
        if rotation_at is not None:
            timeout = min(timeout, max(0.0, rotation_at - time.monotonic()))
        return timeout

    @staticmethod
    def _read_result(read_task: asyncio.Task) -> str:
        try:
            return read_task.result()
        except StopAsyncIteration:
            # Surface as an exception (not a clean return) so the caller's
            # reconnect loop hits its `except` branch and respects its backoff
            # -- otherwise a server that keeps closing the stream would
            # trigger a tight reconnect loop.
            raise ConnectionError("Watch stream closed by server") from None

    async def _finish_rotation(
        self, task: asyncio.Task, current: _WatchStream, started_at: float
    ):
        """Swap in a completed rotation, or report a failed attempt.

        Returns the replacement stream after a swap, or None after a failure.
        The caller owns the retry schedule so consecutive failures can back off.
        """
        now = time.monotonic()
        try:
            replacement, new_cache, replay_count = task.result()
        except _WatchRotationError as exc:
            record_watch_rotation(self._resource_name, "aborted")
            logger.info(
                "watch rotation aborted resource=%s old_age_seconds=%.1f "
                "replayed=%d elapsed_seconds=%.1f result=aborted error=%s",
                self._resource_name,
                now - current.opened_at,
                exc.replay_count,
                now - started_at,
                exc.cause,
            )
            return None

        if self._enable_cache:
            with self._cache_lock:
                self._cache = new_cache
        self._rotation_retry_delay = 0.0
        record_watch_rotation(self._resource_name, "swapped")
        logger.info(
            "watch rotation swapped resource=%s old_age_seconds=%.1f "
            "replayed=%d elapsed_seconds=%.1f result=swapped",
            self._resource_name,
            now - current.opened_at,
            replay_count,
            now - started_at,
        )
        return replacement

    @staticmethod
    def _next_abort_delay(previous: float, max_age: float) -> float:
        """Return the retry delay after a failed rotation attempt.

        The first failure uses the ordinary watch reconnect backoff; each
        consecutive failure doubles it, capped at the stream max age. The cap
        keeps a mixed-version rolling upgrade, where an older server never
        emits the marker, from turning into a fleet-wide replay storm.
        """
        if previous <= 0:
            return watch_reconnect_delay()
        return min(previous * 2, max(max_age, previous))

    @staticmethod
    async def _cancel_tasks(*tasks: Optional[asyncio.Task]) -> None:
        pending = [task for task in tasks if task is not None and not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            # ``return_exceptions`` keeps a child's cancellation from escaping,
            # while a cancellation of *this* task still propagates through the
            # gather. Suppressing CancelledError directly would swallow it and
            # leave the watch loop running.
            await asyncio.gather(*pending, return_exceptions=True)

    async def _consume_watch_stream(
        self,
        current: _WatchStream,
        params: Dict[str, Any],
        callback,
        stop_condition,
        max_age: float,
    ) -> Optional[_WatchStream]:
        """Read ``current`` until it ends, a stop condition matches, or a
        replacement is ready.

        Returns the replacement after a successful rotation, or None when the
        stop condition matched. Stream errors propagate so the caller handles
        them exactly like an unrotated watch.
        """
        rotation_delay = _rotation_delay_seconds(max_age)
        rotation_at = (
            None if rotation_delay is None else time.monotonic() + rotation_delay
        )
        rotation_task: Optional[asyncio.Task] = None
        rotation_started_at = 0.0
        read_task = asyncio.ensure_future(current.lines.__anext__())
        read_deadline = time.monotonic() + _WATCH_READ_TIMEOUT_SECONDS
        try:
            while True:
                now = time.monotonic()
                if self._rotation_due(rotation_at, rotation_task, now):
                    rotation_started_at = now
                    rotation_task = asyncio.ensure_future(
                        self._connect_rotated_stream(params)
                    )

                waiters = {read_task}
                if rotation_task is not None:
                    waiters.add(rotation_task)
                done, _ = await asyncio.wait(
                    waiters,
                    timeout=self._wait_timeout(
                        read_deadline, rotation_at, rotation_task
                    ),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                now = time.monotonic()

                if read_task in done:
                    line = self._read_result(read_task)
                    read_task = asyncio.ensure_future(current.lines.__anext__())
                    read_deadline = now + _WATCH_READ_TIMEOUT_SECONDS
                    if line and await self._handle_watch_line(
                        line, callback, stop_condition
                    ):
                        return None
                    continue

                if rotation_task is not None and rotation_task in done:
                    task, rotation_task = rotation_task, None
                    replacement = await self._finish_rotation(
                        task, current, rotation_started_at
                    )
                    if replacement is not None:
                        return replacement
                    self._rotation_retry_delay = self._next_abort_delay(
                        self._rotation_retry_delay, max_age
                    )
                    rotation_at = time.monotonic() + self._rotation_retry_delay
                    continue

                if rotation_task is not None and not rotation_task.done():
                    continue
                if now >= read_deadline:
                    # Re-raise as asyncio.TimeoutError (not the built-in
                    # TimeoutError) -- on Python 3.10 they are distinct classes
                    # and callers may catch the asyncio variant.
                    raise asyncio.TimeoutError("watch timeout")
        finally:
            if rotation_task is not None:
                # The read loop left before the replacement finished (old
                # stream closed, stop condition, or cancellation). The
                # replacement is discarded, so count the attempt as aborted.
                record_watch_rotation(self._resource_name, "aborted")
            await self._cancel_tasks(read_task, rotation_task)

    async def _awatch_session(self, params, callback, stop_condition) -> None:
        """Run one watch connection, rotating it at the configured max age."""
        max_age = float(
            os.getenv(
                envs.WATCH_STREAM_MAX_AGE_ENV,
                envs.WATCH_STREAM_MAX_AGE_SECONDS,
            )
        )
        self._rotation_retry_delay = 0.0
        current = await self._open_watch_stream(params, mark_replay_end=False)
        try:
            # Connection is up. The server's replay_existing=True snapshot
            # that follows is authoritative, so drop any stale entries from a
            # prior session -- items deleted while we were disconnected won't
            # get a DELETED event (already gone from DB) and would otherwise
            # persist in the cache forever. Flip _watch_started here (not
            # before connect) so a failed connect doesn't leave list()/get()
            # reading an empty cache while believing it's authoritative.
            first_start = False
            if self._enable_cache:
                with self._cache_lock:
                    self._cache.clear()
                    self._initial_sync_logged = False
                    first_start = not self._watch_started
                    self._watch_started = True
                if first_start:
                    logger.debug(f"cache-service-instances cache watch started")

            while True:
                replacement = await self._consume_watch_stream(
                    current, params, callback, stop_condition, max_age
                )
                if replacement is None:
                    return
                await current.aclose()
                current = replacement
        finally:
            await current.aclose()

    async def awatch(
        self,
        callback: Optional[
            Union[Callable[[Event], None], Callable[[Event], Awaitable[Any]]]
        ] = None,
        stop_condition: Optional[Callable[[Event], bool]] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        if params is None:
            params = {}
        params["watch"] = "true"

        if stop_condition is None:
            stop_condition = lambda event: False

        try:
            await self._awatch_session(params, callback, stop_condition)
        finally:
            # When awatch is no longer running the cache is not authoritative
            # -- flip _watch_started=False so list()/get() fall back to direct
            # API calls until the next successful (re)connect. Done under the
            # lock together with the clear so concurrent readers can't observe
            # (_watch_started=True, cache=empty). Rotation never touches this
            # flag: the replacement is live before the old stream is closed.
            if self._enable_cache:
                with self._cache_lock:
                    if self._watch_started:
                        self._watch_started = False
                        self._cache.clear()

    def get_cached(self, id: int) -> Optional[CacheServiceInstancePublic]:
        """Read the current watch snapshot without falling back to HTTP.

        A disconnected or disabled cache cannot establish current ownership.
        Callers that permit control-plane HTTP should use get() instead.
        """
        with self._cache_lock:
            if not self._enable_cache or not self._watch_started:
                raise ServiceUnavailableException(
                    message="CacheServiceInstance cache is not synchronized"
                )
            return self._cache.get(id)

    def get(self, id: int, use_cache: bool = True) -> CacheServiceInstancePublic:
        """
        Get a resource by ID.

        Args:
            id: Resource ID
            use_cache: Whether to use cache. Defaults to True (use cache if available).
                      Automatically falls back to API if cache watch is not running.

        Returns:
            Resource object
        """
        # Atomically check _watch_started and read from the cache so awatch's
        # teardown can't slip between the two and leave us returning a miss.
        if use_cache and self._enable_cache:
            with self._cache_lock:
                if self._watch_started and id in self._cache:
                    logger.trace(f"Cache hit for cacheserviceinstance {id}")
                    return self._cache[id]

        # Fall back to API call. Do NOT write the result into the cache:
        # the awatch stream is the single source of truth, and a concurrent
        # DELETED/UPDATED event arriving during this API call could be
        # overwritten by a stale result here.
        response = self._client.get_httpx_client().get(f"{self._url}/{id}")
        raise_if_response_error(response)
        return CacheServiceInstancePublic.model_validate(response.json())

    def create(self, model_create: CacheServiceInstanceCreate):
        response = self._client.get_httpx_client().post(
            self._url,
            content=model_create.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        raise_if_response_error(response)
        return CacheServiceInstancePublic.model_validate(response.json())

    def update(self, id: int, model_update: CacheServiceInstanceUpdate):
        response = self._client.get_httpx_client().put(
            f"{self._url}/{id}",
            content=model_update.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        raise_if_response_error(response)
        return CacheServiceInstancePublic.model_validate(response.json())

    def delete(self, id: int):
        response = self._client.get_httpx_client().delete(f"{self._url}/{id}")
        raise_if_response_error(response)
