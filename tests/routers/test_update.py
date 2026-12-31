import asyncio
import logging
import time
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack import __version__
from gpustack.routes import update as update_route
from gpustack.routes.update import is_newer_version
from gpustack.server import update_check


def test_is_newer_version():
    test_cases = [
        ("1.0.0", "0.2.3", True),
        ("0.2.1", "0.2.0", True),
        ("0.2.1", "0.1.0", True),
        ("0.2.0", "0.1.0", True),
        ("0.1.0", "0.2.0", False),
        ("0.1.0", "0.1.0", False),
        ("0.1.0", "0.1.0rc1", True),
        ("0.3.0", "0.3.1rc1", False),
        ("0.3.1", "0.3.1rc1", True),
        ("0.0.0", "0.0.0", False),
    ]

    for given, current, expected in test_cases:
        assert is_newer_version(given, current) == expected


@pytest.fixture
def update_requests(monkeypatch):
    """Record the update service URLs a released build would request."""
    requested = []

    async def fake_do_get_update(update_check_url=None, timeout=3):
        requested.append(update_check_url)
        return update_check.UpdateResponse(latest_version="99.0.0")

    monkeypatch.setattr(update_check, "is_dev_version", lambda: False)
    monkeypatch.setattr(update_check, "cached_update", None)
    monkeypatch.setattr(update_check, "cache_timestamp", None)
    monkeypatch.setattr(update_check, "do_get_update", fake_do_get_update)
    return requested


@pytest.mark.asyncio
async def test_update_route_skips_the_update_service_when_disabled(
    config, monkeypatch, update_requests
):
    monkeypatch.setattr(config, "disable_update_check", True)

    response = await update_route.update()

    assert update_requests == []
    assert response.latest_version == __version__


@pytest.mark.asyncio
async def test_update_route_queries_the_configured_update_service(
    config, monkeypatch, update_requests
):
    monkeypatch.setattr(config, "disable_update_check", False)
    monkeypatch.setattr(config, "update_check_url", "https://updates.example.com")
    monkeypatch.setattr(update_route, "__version__", "1.0.0")

    response = await update_route.update()

    assert update_requests == ["https://updates.example.com"]
    assert response.latest_version == "99.0.0"


@pytest.fixture
def update_client(config, monkeypatch):
    """Exercise the query parameter and wire response without a live server."""
    monkeypatch.setattr(config, "disable_update_check", False)
    monkeypatch.setattr(config, "update_check_url", "https://updates.example.com")
    monkeypatch.setattr(update_route, "__version__", "2.0.0")
    monkeypatch.setattr(update_check, "__version__", "2.0.0")
    monkeypatch.setattr(update_check, "cached_update", None)
    monkeypatch.setattr(update_check, "cache_timestamp", None)
    app = FastAPI()
    app.include_router(update_route.router, prefix="/update")
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    "disabled, version, expected",
    [
        (True, "2.0.0", "disabled"),
        (False, "0.0.0", "development"),
    ],
)
def test_manual_check_skips_service(
    config, monkeypatch, update_client, disabled, version, expected
):
    monkeypatch.setattr(config, "disable_update_check", disabled)
    monkeypatch.setattr(update_route, "__version__", version)
    monkeypatch.setattr(update_check, "__version__", version)
    fetch = AsyncMock()
    monkeypatch.setattr(update_check, "do_get_update", fetch)

    assert update_client.get("/update/").json() == {"latest_version": version}
    assert update_client.get("/update/?refresh=true").json() == {
        "latest_version": version,
        "status": expected,
    }
    fetch.assert_not_awaited()


@pytest.mark.parametrize(
    "remote, expected, status",
    [
        ("2.0.1", "2.0.1", "available"),
        ("2.0.0", "2.0.0", "current"),
        ("1.9.0", "2.0.0", "current"),
    ],
)
def test_manual_check_refreshes_cached_version(
    monkeypatch, update_client, remote, expected, status
):
    fetch = AsyncMock(
        side_effect=[
            httpx.Response(
                200,
                request=httpx.Request("GET", "https://updates.example.com"),
                json={"latest_version": version, "status": "disabled"},
            )
            for version in ("2.0.5", remote, "2.1.0")
        ]
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", fetch)
    assert update_client.get("/update/").json() == {"latest_version": "2.0.5"}
    assert update_client.get("/update/").json() == {"latest_version": "2.0.5"}
    assert fetch.await_count == 1
    response = update_client.get("/update/?refresh=true&update_check_url=other")
    assert response.json() == {"latest_version": expected, "status": status}
    assert fetch.await_args.args == ("https://updates.example.com",)
    assert update_client.get("/update/").json() == {"latest_version": expected}
    assert fetch.await_count == 2

    update_check.cache_timestamp -= 12 * 60 * 60 + 1
    assert update_client.get("/update/").json() == {"latest_version": "2.1.0"}
    assert fetch.await_count == 3


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("https://updates.example.com/?token=secret"),
        httpx.Response(200, json={"latest_version": "invalid-secret"}),
        httpx.Response(200, json={"message": "secret"}),
        httpx.Response(500, text="secret"),
    ],
)
def test_failed_manual_check_keeps_valid_cache(
    monkeypatch, update_client, caplog, failure
):
    caplog.set_level(logging.DEBUG, logger=update_check.__name__)
    if isinstance(failure, httpx.Response):
        failure.request = httpx.Request(
            "GET", "https://updates.example.com/?token=secret"
        )
    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(side_effect=[failure]))
    update_check.cached_update = update_check.UpdateResponse(latest_version="2.1.0")
    timestamp = update_check.cache_timestamp = time.time()

    assert update_client.get("/update/?refresh=true").json() == {
        "status": "unavailable",
        "latest_version": "2.0.0",
    }
    assert "secret" not in caplog.text
    assert update_client.get("/update/").json() == {"latest_version": "2.1.0"}
    assert update_check.cache_timestamp == timestamp


@pytest.mark.asyncio
async def test_concurrent_checks_share_the_request_and_preserve_manual_result(
    monkeypatch, update_requests
):
    started = asyncio.Event()
    release = asyncio.Event()
    result = update_check.UpdateResponse(latest_version="2.4.0")

    async def delayed(url):
        started.set()
        await release.wait()
        return result

    fetch = AsyncMock(side_effect=delayed)
    monkeypatch.setattr(update_check, "do_get_update", fetch)
    automatic = asyncio.create_task(update_check.get_update())
    await started.wait()
    manual = [
        asyncio.create_task(update_check.get_update(refresh=True)) for _ in range(2)
    ]
    await asyncio.sleep(0)
    release.set()
    assert await asyncio.gather(automatic, *manual) == [result] * 3
    fetch.assert_awaited_once()
    assert await update_check.get_update() == result


def test_automatic_check_caches_fallback_when_unavailable(monkeypatch, update_client):
    fetch = AsyncMock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(httpx.AsyncClient, "get", fetch)
    assert update_client.get("/update/").json() == {"latest_version": "2.0.0"}
    assert update_client.get("/update/").json() == {"latest_version": "2.0.0"}
    fetch.assert_awaited_once()


def test_manual_check_cannot_confirm_invalid_running_version(
    monkeypatch, update_client
):
    monkeypatch.setattr(update_route, "__version__", "invalid")
    monkeypatch.setattr(update_check, "__version__", "invalid")
    fetch = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "get", fetch)
    assert update_client.get("/update/?refresh=true").json()["status"] == "unavailable"
    fetch.assert_not_awaited()
