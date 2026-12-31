import asyncio
import time
import logging
from typing import Optional
import httpx
from packaging.version import Version
from pydantic import BaseModel

from gpustack import __version__
from gpustack.utils import platform

logger = logging.getLogger(__name__)

cached_update = None
cache_timestamp = None
_in_flight: Optional[asyncio.Task] = None
UPDATE_CACHE_TIMEOUT = 12 * 60 * 60
UPDATE_CHECK_INTERVAL = 12 * 60 * 60
UPDATE_CHECK_URL = "https://update-service.gpustack.ai"


def is_dev_version() -> bool:
    return "0.0.0" in __version__


class UpdateResponse(BaseModel):
    latest_version: str


async def get_update(
    update_check_url: Optional[str] = None, *, refresh: bool = False
) -> Optional[UpdateResponse]:
    if is_dev_version():
        return UpdateResponse(latest_version=__version__)

    global cached_update, cache_timestamp, _in_flight

    if (
        refresh
        or cached_update is None
        or cache_timestamp is None
        or time.time() - cache_timestamp > UPDATE_CACHE_TIMEOUT
    ):
        # Automatic and manual checks share one request. A caller leaving
        # must not cancel the fetch that other callers are waiting for.
        if _in_flight is None or _in_flight.done():
            _in_flight = asyncio.create_task(do_get_update(update_check_url))
        task = _in_flight
        fetched = await asyncio.shield(task)
        # Automatic checks cache a fallback during an outage. A failed manual
        # check must neither replace a valid result nor extend its lifetime.
        if fetched is None and refresh:
            return None
        result = fetched or UpdateResponse(latest_version=__version__)
        if task is _in_flight:
            cached_update = result
            cache_timestamp = time.time()
        return result

    return cached_update


async def do_get_update(
    update_check_url: Optional[str] = None,
    timeout: int = 3,
) -> Optional[UpdateResponse]:
    if update_check_url is None:
        update_check_url = UPDATE_CHECK_URL

    try:
        # Only cache a release if both versions can actually be compared.
        Version(__version__)
        os_name = platform.system()
        arch = platform.arch()
        headers = {"User-Agent": f"gpustack/{__version__} ({os_name}; {arch})"}
        params = {"os": os_name, "arch": arch, "version": __version__}

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                update_check_url, headers=headers, params=params
            )
            response.raise_for_status()

            result = UpdateResponse.model_validate(response.json())
            Version(result.latest_version)
            return result
    except Exception:
        logger.debug("Failed to check for updates")
        return None


class UpdateChecker:
    """
    UpdateChecker checks for updates periodically.
    """

    def __init__(
        self, update_check_url: Optional[str] = None, interval=UPDATE_CHECK_INTERVAL
    ):
        self._interval = interval
        self._update_check_url = update_check_url

    async def start(self):
        while True:
            try:
                await get_update(self._update_check_url)
            except Exception:
                logger.error("Failed to get update")
            await asyncio.sleep(self._interval)
