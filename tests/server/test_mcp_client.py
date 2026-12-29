import asyncio
import inspect
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from gpustack import envs
from gpustack.server import mcp_client
from gpustack.server.mcp_client import (
    McpClientError,
    _tools_from_result,
    McpUpstreamAuth,
    validate_mcp_endpoint_url,
)
from gpustack.utils.url_security import uses_safe_worker_resolver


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


# Refused at registration and at dial time, with the reason the shared
# ``url_security`` policy names. The IPv6 rows past the first are spellings of
# a refused IPv4 that policy unwraps before checking: IPv4-mapped, 6to4, Teredo
# (client 169.254.169.254) and the RFC 6052 well-known NAT64 prefix.
REFUSED_ADDRESSES = [
    ("127.0.0.1", "loopback address"),
    ("::1", "loopback address"),
    ("::ffff:127.0.0.1", "loopback address"),
    ("64:ff9b::7f00:1", "loopback address"),
    ("169.254.169.254", "link-local or cloud metadata address"),
    ("fe80::1", "link-local or cloud metadata address"),
    ("100.100.100.200", "link-local or cloud metadata address"),
    ("192.0.0.192", "link-local or cloud metadata address"),
    ("fd00:ec2::254", "link-local or cloud metadata address"),
    ("::ffff:169.254.169.254", "link-local or cloud metadata address"),
    ("2002:a9fe:a9fe::1", "link-local or cloud metadata address"),
    ("2001:0:1234:5678::5601:5601", "link-local or cloud metadata address"),
    ("64:ff9b::a9fe:a9fe", "link-local or cloud metadata address"),
    ("224.0.0.1", "multicast address"),
    ("ff02::1", "multicast address"),
    ("0.0.0.0", "unspecified address"),
    ("::", "unspecified address"),
]

# Private networks are reachable by default -- RFC 1918, ULA and CGNAT alike
# -- so an in-cluster MCP server needs no extra configuration.
REACHABLE_ADDRESSES = [
    "10.1.2.3",
    "192.168.1.1",
    "172.16.0.5",
    "fd00::1",
    "100.64.0.1",
    "93.184.216.34",
]


def _url(address: str) -> str:
    host = f"[{address}]" if ":" in address else address
    return f"https://{host}/mcp"


@pytest.mark.parametrize("address,reason", REFUSED_ADDRESSES)
@pytest.mark.asyncio
async def test_registration_refuses_an_address_the_policy_blocks(address, reason):
    """A literal host is checked without DNS, so the shared classification --
    embedded-IPv4 unwrapping and the non-link-local metadata ranges included
    -- is what answers, with the text the route renders as a 400."""
    refusal = await mcp_client.registration_refusal(_url(address))

    assert refusal is not None
    assert address in refusal
    assert reason in refusal


@pytest.mark.parametrize("address,reason", REFUSED_ADDRESSES)
@pytest.mark.asyncio
async def test_resolve_target_refuses_an_address_the_policy_blocks(address, reason):
    with pytest.raises(McpClientError) as raised:
        await mcp_client._resolve_target(_url(address))

    assert address in str(raised.value)
    assert reason in str(raised.value)


@pytest.mark.parametrize("address", REACHABLE_ADDRESSES)
@pytest.mark.asyncio
async def test_private_networks_are_reachable(address):
    assert await mcp_client.registration_refusal(_url(address)) is None
    await mcp_client._resolve_target(_url(address))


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
        await mcp_client._discover("https://mcp.example.com/mcp", McpUpstreamAuth())

    assert asyncio.get_running_loop().time() - started < 0.5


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


def test_an_rpc_error_redacts_the_encoded_basic_credential():
    """Basic auth puts base64(user:password) on the wire. An upstream that
    echoes the header carries that text, which contains neither the raw
    password nor a substring match for it, so redaction has to know the
    encoded form too -- and it has to be the same encoding the request sends."""
    auth = McpUpstreamAuth(type="basic", username="alice", password="basic-secret")
    headers: dict = {}
    auth.apply(headers)
    encoded = headers["Authorization"].removeprefix("Basic ")

    with pytest.raises(McpClientError) as raised:
        mcp_client._extract_result({"error": {"message": f"rejected {encoded}"}}, auth)

    message = str(raised.value)
    assert encoded not in message
    assert "basic-secret" not in message
    assert "[redacted]" in message


def _resolving_to(*addresses):
    """Make the running loop's ``getaddrinfo`` answer with ``addresses``.

    ``url_security`` resolves through the loop, so stubbing it there keeps the
    shared classification in the test rather than a copy of it.
    """

    async def _getaddrinfo(host, port, *args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))
            for address in addresses
        ]

    return _getaddrinfo


def _unresolving():
    async def _getaddrinfo(host, port, *args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "name or service not known")

    return _getaddrinfo


@pytest.mark.asyncio
async def test_a_name_with_one_refused_address_is_refused_whole(monkeypatch):
    """A name with one safe and one refused address is a rebinding away from the
    refused one, so the whole set is refused rather than the safe subset, and
    the error names the address that was refused."""
    monkeypatch.setattr(
        asyncio.get_running_loop(),
        "getaddrinfo",
        _resolving_to("93.184.216.34", "127.0.0.1"),
    )

    with pytest.raises(McpClientError) as raised:
        await mcp_client._resolve_target("https://mcp.example.com/mcp")

    assert "mcp.example.com resolves to 127.0.0.1" in str(raised.value)
    assert "loopback address" in str(raised.value)
    # Registration and the dial refuse for the same reason, in the same words.
    assert await mcp_client.registration_refusal("https://mcp.example.com/mcp") == str(
        raised.value
    )


@pytest.mark.asyncio
async def test_a_name_that_does_not_resolve_is_admitted_at_registration_only(
    monkeypatch,
):
    """The gateway resolves the name on its own and the first probe reports the
    failure, so a record that does not exist yet is not a policy violation.
    That independence is also the bound of the check: a name that resolves to
    a refused address only later is beyond what registration can see. The
    dial itself has nowhere to connect and says so."""
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", _unresolving())

    assert await mcp_client.registration_refusal("https://mcp.example.com/mcp") is None

    with pytest.raises(McpClientError, match="could not be resolved"):
        await mcp_client._resolve_target("https://mcp.example.com/mcp")


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["discover", "call"])
async def test_both_passes_dial_through_the_safe_worker_connector(monkeypatch, entry):
    """Discovery and a tool call open the same session, and its connector is
    the worker dialer's: the resolver validates the exact address it connects
    to, so a name cannot pass the pre-dial check and then connect elsewhere."""
    seen = []

    @asynccontextmanager
    async def _rpc(session, url, auth):
        seen.append(uses_safe_worker_resolver(session._session))

        async def _call(payload):
            return {"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": []}}

        yield _call

    monkeypatch.setattr(mcp_client, "_streamable_rpc", _rpc)

    if entry == "discover":
        await mcp_client.discover_tools(
            _url("93.184.216.34"), "streamable_http", McpUpstreamAuth()
        )
    else:
        await mcp_client.call_tool(
            _url("93.184.216.34"), "streamable_http", McpUpstreamAuth(), "weather", {}
        )

    assert seen == [True]


def test_the_discovery_cache_is_gone():
    """Every discovery dials the upstream: the two callers are an operator's
    probe and a sync, and a cached answer would report a configuration the
    operator just changed away from."""
    for name in ("_cache", "_cache_set", "_cache_get", "_cache_lock"):
        assert not hasattr(mcp_client, name)
    assert "use_cache" not in inspect.signature(mcp_client.discover_tools).parameters
    assert not hasattr(envs, "MCP_TOOLS_DISCOVER_CACHE_TTL_SECONDS")
    assert not hasattr(envs, "MCP_TOOLS_DISCOVER_CACHE_MAX_ENTRIES")
