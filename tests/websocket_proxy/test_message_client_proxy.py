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
    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            monkeypatch.delenv(key)
    network._get_no_proxy_cidrs.cache_clear()
    yield
    network._get_no_proxy_cidrs.cache_clear()


async def _tunnel_attempts(monkeypatch, server_url):
    targets = []

    async def dial(protocol_factory, host, port, **kwargs):
        targets.append((host, port))
        raise OSError("connection lost")

    # Observe the selected destination without opening a socket.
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
        ("http://server.example", "HTTPS_PROXY", "", ("proxy.example", 3128)),
        (
            "https://server.example.com",
            "HTTPS_PROXY",
            ".example.com",
            ("server.example.com", 443),
        ),
        (
            "https://server.example",
            "HTTPS_PROXY",
            "server.example:443",
            ("server.example", 443),
        ),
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
@pytest.mark.parametrize("path", ["/bad", "\uff0fbad", ":bad-port"])
async def test_invalid_proxy_does_not_log_credentials(
    monkeypatch, proxy_env, caplog, path
):
    monkeypatch.setenv("WSS_PROXY", f"http://proxyuser:secretpass@proxy.example{path}")
    assert await _tunnel_attempts(monkeypatch, "https://server.example") == []
    assert caplog.text.count("Invalid WSS_PROXY configuration") == 2
    assert "proxyuser" not in caplog.text
    assert "secretpass" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra,expected",
    [
        ({}, ("server.example", 443)),
        ({"WSS_PROXY": "socks://socks.example:1080"}, ("server.example", 443)),
        ({"HTTPS_PROXY": "http://proxy.example:3128"}, ("proxy.example", 3128)),
        (
            {
                "WSS_PROXY": "socks5://socks.example:1080",
                "HTTPS_PROXY": "http://proxy.example:3128",
            },
            ("proxy.example", 3128),
        ),
    ],
)
async def test_tunnel_ignores_socks(monkeypatch, proxy_env, extra, expected):
    monkeypatch.setenv("SOCKS_PROXY", "socks5://socks.example:1080")
    for name, value in extra.items():
        monkeypatch.setenv(name, value)
    assert (
        await _tunnel_attempts(monkeypatch, "https://server.example") == [expected] * 2
    )


@pytest.mark.asyncio
async def test_tunnel_ignores_system_proxy(monkeypatch, proxy_env):
    monkeypatch.setattr(
        urllib.request, "getproxies", lambda: {"https": "http://system.example:3128"}
    )
    assert (
        await _tunnel_attempts(monkeypatch, "https://server.example")
        == [("server.example", 443)] * 2
    )


@pytest.mark.asyncio
async def test_tunnel_preserves_dial_error(monkeypatch, proxy_env, caplog):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    connect = AsyncMock(
        side_effect=[ValueError("invalid socket option"), asyncio.CancelledError]
    )
    monkeypatch.setattr(message_client, "connect", connect)
    monkeypatch.setattr(message_client.asyncio, "sleep", AsyncMock())
    await message_client.MessageClient("https://server.example", uuid.uuid4()).run()
    assert "invalid socket option" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_url,override",
    [("http://server.example", "WS_PROXY"), ("https://server.example", "WSS_PROXY")],
)
async def test_tunnel_proxy_precedence_on_reconnect(
    monkeypatch, proxy_env, server_url, override
):
    monkeypatch.setenv("HTTP_PROXY", "http://fallback.example:80")
    monkeypatch.setenv("HTTPS_PROXY", "http://forward.example:3128")
    monkeypatch.setenv(override, "https://override.example:8443")
    proxies = []

    async def connect(uri, **kwargs):
        proxies.append(kwargs["proxy"])
        if len(proxies) == 1:
            monkeypatch.delenv(override)
            raise OSError("connection lost")
        raise asyncio.CancelledError

    monkeypatch.setattr(message_client, "connect", connect)
    monkeypatch.setattr(message_client.asyncio, "sleep", AsyncMock())
    await message_client.MessageClient(server_url, uuid.uuid4()).run()
    assert proxies == ["https://override.example:8443", "http://forward.example:3128"]
