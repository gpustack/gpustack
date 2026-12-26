import asyncio
import ipaddress
import socket
from types import SimpleNamespace

import pytest

from gpustack import envs
from gpustack.server import mcp_client
from gpustack.server.mcp_client import (
    McpClientError,
    _refuse_address,
    _tools_from_result,
    McpUpstreamAuth,
    validate_mcp_endpoint_url,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://mcp.example.com/mcp",
        "http://10.0.0.1:8080/mcp",
        "https://mcp.example.com",
    ],
)
def test_valid_endpoint_urls(url):
    assert validate_mcp_endpoint_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "ftp://mcp.example.com/mcp",
        "https://user:pass@mcp.example.com/mcp",
        "https://mcp.example.com/mcp#fragment",
        "https://mcp.example.com:not-a-port/",
    ],
)
def test_invalid_endpoint_urls(url):
    with pytest.raises(ValueError):
        validate_mcp_endpoint_url(url)


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "::1",
        "169.254.169.254",
        "fe80::1",
        "224.0.0.1",
        "0.0.0.0",
        "240.0.0.1",
    ],
)
def test_addresses_no_allowlist_can_reach(address):
    """Loopback, link-local (the cloud metadata address), multicast,
    reserved and unspecified space are refused outright -- an operator
    allowlists private CIDRs, not these."""
    assert _refuse_address(ipaddress.ip_address(address)) is not None


@pytest.mark.parametrize(
    "address",
    ["10.1.2.3", "192.168.1.1", "172.16.0.5", "fd00::1"],
)
def test_private_addresses_need_an_allowlist(address, monkeypatch):
    ip = ipaddress.ip_address(address)
    assert _refuse_address(ip) == "private address"

    monkeypatch.setattr(
        "gpustack.envs.MCP_ALLOW_PRIVATE_CIDRS",
        "10.0.0.0/8,192.168.0.0/16,172.16.0.0/12,fd00::/8",
    )
    assert _refuse_address(ip) is None


def test_loopback_stays_refused_even_when_allowlisted(monkeypatch):
    monkeypatch.setattr(
        "gpustack.envs.MCP_ALLOW_PRIVATE_CIDRS", "127.0.0.0/8,169.254.0.0/16"
    )
    assert _refuse_address(ipaddress.ip_address("127.0.0.1")) == "loopback address"
    assert (
        _refuse_address(ipaddress.ip_address("169.254.169.254")) == "link-local address"
    )


def test_public_addresses_are_reachable():
    assert _refuse_address(ipaddress.ip_address("93.184.216.34")) is None


def test_tools_are_parsed_and_capped_by_the_caller():
    result = {
        "tools": [
            {"name": "search", "description": "Search the docs"},
            {"name": "fetch", "inputSchema": {"type": "object"}},
            {"description": "no name is not a tool"},
            "not an object",
        ]
    }

    tools = _tools_from_result(result)

    assert [tool.name for tool in tools] == ["search", "fetch"]
    assert tools[0].description == "Search the docs"
    assert tools[1].input_schema == {"type": "object"}


def test_an_event_stream_body_yields_the_message_with_the_id():
    body = (
        b"event: message\n"
        b'data: {"jsonrpc":"2.0","id":1,"result":{"tools":[]}}\n'
        b"\n"
        b"event: message\n"
        b'data: {"jsonrpc":"2.0","id":2,"result":{"protocolVersion":"2025-03-26"}}\n'
        b"\n"
    )
    # Position is not identity: the reply for id 1 is still the one for id 1
    # even when a later message sits after it.
    assert mcp_client._event_stream_message_by_id(body, 1)["id"] == 1
    assert mcp_client._event_stream_message_by_id(body, 2)["id"] == 2


def test_a_garbage_event_stream_body_is_not_a_message():
    assert mcp_client._event_stream_message_by_id(b"data: not-json\n\n", 1) is None


def test_an_rpc_error_is_surfaced():
    from gpustack.server.mcp_client import _extract_result

    with pytest.raises(McpClientError, match="no such tool"):
        _extract_result({"error": {"message": "no such tool"}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "challenge,expected",
    [
        (
            'Bearer resource_metadata="https://auth.example.com'
            '/.well-known/oauth-protected-resource"',
            "requires OAuth",
        ),
        (
            'Bearer error="invalid_token", error_description="token expired"',
            "requires OAuth",
        ),
        ('Basic realm="mcp"', "upstream answered 401"),
        ("Bearer", "upstream answered 401"),
    ],
    ids=["resource-metadata", "bearer-error", "basic", "bare-bearer"],
)
async def test_a_401_names_oauth_only_when_the_upstream_asks_for_it(
    challenge, expected
):
    """An OAuth upstream is a configuration dead end, not a connectivity
    problem: the probe message must say which of the two it is."""
    session = _fake_session(
        [_FakeResponse(status=401, headers={"WWW-Authenticate": challenge})]
    )

    with pytest.raises(McpClientError, match=expected):
        await mcp_client._post_json(
            session, "https://mcp.example.com/mcp", {"id": 1}, McpUpstreamAuth()
        )


@pytest.mark.asyncio
async def test_a_plain_401_still_reports_an_auth_failure():
    session = _fake_session([_FakeResponse(status=401)])

    with pytest.raises(McpClientError, match="upstream answered 401"):
        await mcp_client._post_json(
            session, "https://mcp.example.com/mcp", {"id": 1}, McpUpstreamAuth()
        )


class _FakeContent:
    def __init__(self, body: bytes):
        self._body = body
        self.iterated = False

    async def iter_chunked(self, size):
        self.iterated = True
        for start in range(0, len(self._body), size):
            yield self._body[start : start + size]


class _FakeResponse:
    def __init__(self, body=b"", status=200, headers=None):
        self.status = status
        self.headers = headers or {}
        self.content = _FakeContent(body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.posts = []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self._responses.pop(0)


def _fake_session(responses, max_bytes=1024):
    return SimpleNamespace(
        _session=_FakeClient(responses),
        _headers=lambda auth: {},
        _max_bytes=max_bytes,
        _timeout=SimpleNamespace(total=5),
        protocol_version=mcp_client.MCP_PROTOCOL_VERSION,
    )


@pytest.mark.asyncio
async def test_the_initialized_notification_is_bounded_and_does_not_redirect():
    notification_response = _FakeResponse(body=b"ignored")
    session = _fake_session(
        [
            _FakeResponse(
                body=(
                    b'{"jsonrpc":"2.0","id":1,'
                    b'"result":{"protocolVersion":"2025-03-26"}}'
                ),
                headers={
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": "s1",
                },
            ),
            notification_response,
            _FakeResponse(
                body=b'{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}',
                headers={"Content-Type": "application/json"},
            ),
        ]
    )

    tools = await mcp_client._discover_streamable(
        session, "https://mcp.example.com/mcp", McpUpstreamAuth(), 10
    )

    assert tools == []
    notification = session._session.posts[1][1]
    assert notification["allow_redirects"] is False
    assert notification["json"] == {
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
    }
    assert notification_response.content.iterated is True


@pytest.mark.asyncio
async def test_the_initialize_session_and_protocol_are_recorded():
    session = _fake_session(
        [
            _FakeResponse(
                body=(
                    b'{"jsonrpc":"2.0","id":1,'
                    b'"result":{"protocolVersion":"2026-07-28"}}'
                ),
                headers={
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": "s1",
                },
            ),
            _FakeResponse(body=b"ignored"),
            _FakeResponse(
                body=b'{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}',
                headers={"Content-Type": "application/json"},
            ),
        ]
    )

    async with mcp_client._streamable_rpc(
        session, "https://mcp.example.com/mcp", McpUpstreamAuth()
    ) as call:
        await call({"id": 2, "method": "tools/list"})

    assert session.session_required is True
    assert session.protocol_version == "2026-07-28"


@pytest.mark.asyncio
async def test_a_stateless_upstream_is_recorded_as_not_requiring_a_session():
    session = _fake_session(
        [
            _FakeResponse(
                body=(
                    b'{"jsonrpc":"2.0","id":1,'
                    b'"result":{"protocolVersion":"2025-03-26"}}'
                ),
                headers={"Content-Type": "application/json"},
            ),
            _FakeResponse(
                body=b'{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}',
                headers={"Content-Type": "application/json"},
            ),
        ]
    )

    async with mcp_client._streamable_rpc(
        session, "https://mcp.example.com/mcp", McpUpstreamAuth()
    ) as call:
        await call({"id": 2, "method": "tools/list"})

    assert session.session_required is False
    assert session.protocol_version == "2025-03-26"


@pytest.mark.asyncio
async def test_streamable_event_stream_replies_are_matched_by_id_across_pages():
    first_page = (
        b'data: {"jsonrpc":"2.0","id":3,"result":{"tools":[]}}\n\n'
        b'data: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"first"}],'
        b'"nextCursor":"c"}}\n\n'
    )
    second_page = (
        b'data: {"jsonrpc":"2.0","id":2,"result":{"tools":[]}}\n\n'
        b'data: {"jsonrpc":"2.0","id":3,"result":{"tools":[{"name":"second"}]}}\n\n'
    )
    session = _fake_session(
        [
            _FakeResponse(
                body=(
                    b'{"jsonrpc":"2.0","id":1,'
                    b'"result":{"protocolVersion":"2025-03-26"}}'
                ),
                headers={"Content-Type": "application/json"},
            ),
            _FakeResponse(
                body=first_page, headers={"Content-Type": "text/event-stream"}
            ),
            _FakeResponse(
                body=second_page, headers={"Content-Type": "text/event-stream"}
            ),
        ]
    )

    tools = await mcp_client._discover_streamable(
        session, "https://mcp.example.com/mcp", McpUpstreamAuth(), 10
    )

    # Each page carries a decoy with the other id first; position is not identity.
    assert [tool.name for tool in tools] == ["first", "second"]


@pytest.mark.asyncio
async def test_the_whole_discovery_pass_is_bounded_by_one_deadline(monkeypatch):
    monkeypatch.setattr(envs, "MCP_TOOLS_DISCOVER_TIMEOUT_SECONDS", 0.01)

    class _SlowSession:
        async def __aenter__(self):
            await asyncio.sleep(1)
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(mcp_client, "_Session", lambda *args, **kwargs: _SlowSession())
    started = asyncio.get_running_loop().time()

    with pytest.raises(McpClientError, match="timed out"):
        await mcp_client._discover(
            "https://mcp.example.com/mcp", None, McpUpstreamAuth()
        )

    assert asyncio.get_running_loop().time() - started < 0.5


@pytest.fixture
def cache_state(monkeypatch):
    """Give each test its own cache and loop-bound guard."""
    monkeypatch.setattr(mcp_client, "_cache", {})
    monkeypatch.setattr(mcp_client, "_cache_locks", {})
    monkeypatch.setattr(mcp_client, "_cache_guard", asyncio.Lock())
    yield


def test_the_cache_drops_expired_and_oldest_entries(monkeypatch, cache_state):
    monkeypatch.setattr(envs, "MCP_TOOLS_DISCOVER_CACHE_TTL_SECONDS", 60)
    monkeypatch.setattr(envs, "MCP_TOOLS_DISCOVER_CACHE_MAX_ENTRIES", 2)

    mcp_client._cache_set("a", mcp_client.McpDiscoveryResult())
    mcp_client._cache_set("b", mcp_client.McpDiscoveryResult())
    mcp_client._cache_set("c", mcp_client.McpDiscoveryResult())

    assert set(mcp_client._cache) == {"b", "c"}


@pytest.mark.asyncio
async def test_an_expired_entry_is_not_returned(monkeypatch, cache_state):
    monkeypatch.setattr(envs, "MCP_TOOLS_DISCOVER_CACHE_TTL_SECONDS", 0)

    mcp_client._cache_set("a", mcp_client.McpDiscoveryResult())

    assert await mcp_client._cache_get("a") is None
    assert "a" not in mcp_client._cache


@pytest.mark.asyncio
async def test_the_lock_table_retires_an_unused_entry(cache_state):
    async with mcp_client._cache_lock("k"):
        assert "k" in mcp_client._cache_locks

    assert "k" not in mcp_client._cache_locks


@pytest.mark.asyncio
async def test_concurrent_discoveries_share_one_lock(cache_state):
    entered = asyncio.Event()
    release = asyncio.Event()
    seen = []

    async def worker():
        async with mcp_client._cache_lock("k"):
            seen.append(mcp_client._cache_locks["k"])
            entered.set()
            await release.wait()

    first = asyncio.create_task(worker())
    await entered.wait()
    second = asyncio.create_task(worker())
    await asyncio.sleep(0)

    # The second caller queues on the same entry rather than replacing it.
    assert len(mcp_client._cache_locks) == 1
    release.set()
    await asyncio.gather(first, second)

    assert len(seen) == 2
    assert seen[0] is seen[1]
    assert "k" not in mcp_client._cache_locks


def test_an_rpc_error_redacts_the_configured_secrets_and_is_bounded():
    auth = McpUpstreamAuth(
        type="headers",
        token="bearer-secret",
        password="basic-secret",
        headers={"x-api-key": "header-secret"},
    )
    detail = "rejected bearer-secret basic-secret header-secret " + "x" * 1000

    with pytest.raises(McpClientError) as raised:
        mcp_client._extract_result({"error": {"message": detail}}, auth)

    message = str(raised.value)
    assert "bearer-secret" not in message
    assert "basic-secret" not in message
    assert "header-secret" not in message
    assert "[redacted]" in message
    assert len(message) < 600


@pytest.mark.asyncio
async def test_the_pinned_resolver_falls_back_to_any_port_for_the_host():
    from aiohttp.abc import ResolveResult

    result = ResolveResult(
        hostname="mcp.example.com",
        host="93.184.216.34",
        port=443,
        family=socket.AF_INET,
        proto=0,
        flags=socket.AI_NUMERICHOST,
    )
    resolver = mcp_client._PinnedResolver({("mcp.example.com", 443): [result]})

    assert await resolver.resolve("mcp.example.com", 0) == [result]
    assert await resolver.resolve("mcp.example.com", 80) == [result]
    with pytest.raises(OSError):
        await resolver.resolve("other.example.com", 443)
