import asyncio
import contextlib
import json
import logging
import threading
from typing import Any, Callable, Dict, Optional, Union, Awaitable

import httpx
from gpustack.api.exceptions import (
    raise_if_response_error,
    async_raise_if_response_error,
    ServiceUnavailableException,
)
from gpustack.server.bus import Event, EventType
from gpustack.schemas import *
from gpustack.schemas.common import Pagination

from .generated_http_client import HTTPClient

logger = logging.getLogger(__name__)

# How long a watch waits for its response headers, and then for each line. The
# Server sends an empty line in a quiet stream at least every
# 2 * _HEARTBEAT_INTERVAL_SECONDS (30), so silence for longer means it is gone.
WATCH_IDLE_TIMEOUT_SECONDS = 45


class CacheServiceInstanceClient:
    def __init__(self, client: HTTPClient, enable_cache: bool = True):
        self._client = client
        self._url = "/cache-service-instances"
        self._enable_cache = enable_cache
        self._cache: Dict[int, CacheServiceInstancePublic] = {}
        self._cache_lock = threading.Lock()
        self._watch_started = False
        self._initial_sync_logged = False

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

    async def _update_cache_from_event(self, event: Event):
        """Update cache based on received event.

        Runs on the awatch event loop. Network I/O uses the async httpx
        client and happens outside the cache lock, so concurrent readers
        (list/get) are never blocked waiting on HTTP.
        """
        if not self._enable_cache:
            return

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
                    item = self._cache.pop(event.id, None)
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
                    self._cache.pop(item.id, None)
                    logger.debug(f"Cache: removed cacheserviceinstance {item.id}")
                else:  # CREATED or UPDATED
                    self._cache[item.id] = item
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
        *,
        on_activity: Optional[Callable[[], None]] = None,
    ):
        """Watch events, reporting validated headers and frames as activity."""
        if params is None:
            params = {}
        params["watch"] = "true"

        if stop_condition is None:
            stop_condition = lambda event: False

        with self._client.get_httpx_client().stream(
            "GET",
            self._url,
            params=params,
            timeout=httpx.Timeout(
                connect=10, read=WATCH_IDLE_TIMEOUT_SECONDS, write=10, pool=10
            ),
        ) as response:
            raise_if_response_error(response)
            if on_activity is not None:
                on_activity()
            for line in response.iter_lines():
                if on_activity is not None:
                    on_activity()
                if line:
                    event_data = json.loads(line)
                    event = Event(**event_data)
                    if callback:
                        callback(event)
                    if stop_condition(event):
                        break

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
            async with contextlib.AsyncExitStack() as stack:
                # The read timeout is off because a quiet stream is normal;
                # the idle check below bounds the body. The response headers
                # get the same bound here: a load balancer can accept the
                # connection for a Server that is gone, and nothing else
                # would ever end the wait for them.
                response = await asyncio.wait_for(
                    stack.enter_async_context(
                        self._client.get_async_httpx_client().stream(
                            "GET",
                            self._url,
                            params=params,
                            timeout=httpx.Timeout(
                                connect=10, read=None, write=10, pool=10
                            ),
                        )
                    ),
                    timeout=WATCH_IDLE_TIMEOUT_SECONDS,
                )
                await async_raise_if_response_error(response)

                # Connection is up, so the stream now carries every change.
                # The replay of existing items that opens it says nothing about
                # when it is complete, and a cache that answered from the replay
                # alone would report items it has not reached yet as missing.
                # It starts from a full listing instead, read after the stream
                # began: whatever changes later arrives on the stream. This
                # also drops entries from a prior session -- items deleted
                # while disconnected get no DELETED event. Flip _watch_started
                # only now, so that until then list()/get() go to the API.
                first_start = False
                if self._enable_cache:
                    snapshot = await self._list_for_cache(params)
                    with self._cache_lock:
                        self._cache.clear()
                        self._cache.update(snapshot)
                        self._initial_sync_logged = False
                        first_start = not self._watch_started
                        self._watch_started = True
                    if first_start:
                        logger.debug(f"cache-service-instances cache watch started")

                # The stream goes into the cache as fast as it arrives, and the
                # callbacks run in order behind it. A reconnect replays every
                # item, and a callback may take seconds over one (starting a
                # replica, say); read in step with the callbacks, the rest of
                # the replay waited behind it while the cache, already
                # authoritative, answered "no such item" for all of it.
                pending: asyncio.Queue = asyncio.Queue()
                reader = asyncio.create_task(
                    self._read_watch_stream(response.aiter_lines(), pending)
                )
                try:
                    while True:
                        event = await pending.get()
                        if isinstance(event, Exception):
                            raise event
                        # Skip the callback if the event is still ID-only after
                        # cache update (e.g. DELETED for an item this client
                        # never saw). Subscribers like ServeManager call
                        # model_validate(event.data) and would otherwise fail;
                        # also they can't act without the full object.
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
                        if stop_condition(event):
                            break
                finally:
                    reader.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await reader
        finally:
            # When awatch is no longer running the cache is not authoritative
            # — flip _watch_started=False so list()/get() fall back to direct
            # API calls until the next successful (re)connect. Done under
            # the lock together with the clear so concurrent readers can't
            # observe (_watch_started=True, cache=empty).
            if self._enable_cache:
                with self._cache_lock:
                    if self._watch_started:
                        self._watch_started = False
                        self._cache.clear()

    async def _list_for_cache(
        self, params: Dict[str, Any]
    ) -> Dict[Any, CacheServiceInstancePublic]:
        """Every item the watch with ``params`` covers, keyed by id."""
        query = {key: value for key, value in params.items() if key != "watch"}
        query["page"] = -1
        response = await self._client.get_async_httpx_client().get(
            self._url, params=query
        )
        await async_raise_if_response_error(response)
        listed = CacheServiceInstancesPublic.model_validate(response.json())
        return {item.id: item for item in listed.items}

    async def _read_watch_stream(self, lines, pending: asyncio.Queue) -> None:
        """Apply each watch event to the cache and hand it on; hand on the
        error that ends the stream instead."""
        try:
            while True:
                try:
                    line = await asyncio.wait_for(
                        lines.__anext__(), timeout=WATCH_IDLE_TIMEOUT_SECONDS
                    )
                except StopAsyncIteration:
                    # Surface as an exception (not a clean return) so the
                    # caller's reconnect loop hits its `except` branch and
                    # respects its backoff — otherwise a server that keeps
                    # closing the stream would trigger a tight reconnect loop.
                    raise ConnectionError("Watch stream closed by server")
                except asyncio.TimeoutError:
                    # Re-raise as asyncio.TimeoutError (not the built-in
                    # TimeoutError) — on Python 3.10 they are distinct
                    # classes and callers may catch the asyncio variant.
                    raise asyncio.TimeoutError("watch timeout")
                if not line:
                    continue
                event = Event(**json.loads(line))
                if self._enable_cache:
                    await self._update_cache_from_event(event)

                    # Log cache size after initial events (approximately)
                    if (
                        not self._initial_sync_logged
                        and event.type == EventType.CREATED
                    ):
                        with self._cache_lock:
                            cache_size = len(self._cache)
                        if cache_size > 0:
                            self._initial_sync_logged = True
                            logger.debug(
                                f"cache-service-instances cache populated with {cache_size} items"
                            )
                pending.put_nowait(event)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            pending.put_nowait(e)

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
