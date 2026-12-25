import asyncio
import os
import urllib.request
import uuid
from unittest.mock import AsyncMock

import pytest

from gpustack.utils import network
from gpustack.websocket_proxy import message_client


@pytest.fixture
def proxy_env(monkeypatch):
    # Keep the host OS's proxy settings out of websockets' proxy discovery.
    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(
        urllib.request, "getproxies", urllib.request.getproxies_environment
    )
    monkeypatch.setattr(
        urllib.request, "proxy_bypass", urllib.request.proxy_bypass_environment
    )
    network._get_no_proxy_cidrs.cache_clear()
    yield
    network._get_no_proxy_cidrs.cache_clear()


async def _tunnel_attempts(monkeypatch, server_url):
    targets = []

    async def dial(protocol_factory, host, port, **kwargs):
        targets.append((host, port))
        raise OSError("connection lost")

    # Let websockets choose the destination, but stop before opening a socket.
    monkeypatch.setattr(asyncio.get_running_loop(), "create_connection", dial)
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError])
    monkeypatch.setattr(message_client.asyncio, "sleep", sleep)
    client = message_client.MessageClient(server_url, uuid.uuid4())
    with pytest.raises(asyncio.CancelledError):
        await client.run()
    return targets


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,proxy_var,no_proxy,expected",
    [
        ("https://server.example", "HTTPS_PROXY", "", ("proxy.example", 3128)),
        ("http://server.example", "HTTP_PROXY", "", ("proxy.example", 3128)),
        ("https://server.example", None, "", ("server.example", 443)),
        ("https://server.example", "HTTP_PROXY", "", ("server.example", 443)),
        ("https://server.example", "WSS_PROXY", "", ("proxy.example", 3128)),
        ("https://10.1.2.3", "HTTPS_PROXY", "10.1.2.3", ("10.1.2.3", 443)),
        (
            "https://server.example",
            "HTTPS_PROXY",
            "server.example",
            ("server.example", 443),
        ),
        ("https://10.1.2.3", "HTTPS_PROXY", "10.0.0.0/8", ("10.1.2.3", 443)),
    ],
)
async def test_tunnel_proxy_on_connect_and_reconnect(
    monkeypatch, proxy_env, url, proxy_var, no_proxy, expected
):
    if proxy_var:
        monkeypatch.setenv(proxy_var, "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", no_proxy)
    assert await _tunnel_attempts(monkeypatch, url) == [expected, expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/bad", "\uff0fbad"])
async def test_invalid_proxy_does_not_log_credentials(
    monkeypatch, proxy_env, caplog, path
):
    monkeypatch.setenv("WSS_PROXY", f"http://proxyuser:secretpass@proxy.example{path}")
    assert await _tunnel_attempts(monkeypatch, "https://server.example") == []
    assert any("proxy" in record.getMessage().lower() for record in caplog.records)
    assert "proxyuser" not in caplog.text
    assert "secretpass" not in caplog.text
