import ipaddress

import pytest

from gpustack.server.mcp_client import (
    McpClientError,
    _last_sse_message,
    _refuse_address,
    _tools_from_result,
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


def test_an_sse_body_yields_the_last_message():
    body = (
        b"event: message\n"
        b'data: {"jsonrpc":"2.0","id":1,"result":{"tools":[]}}\n'
        b"\n"
        b"event: message\n"
        b'data: {"jsonrpc":"2.0","id":2,"result":{"protocolVersion":"2025-03-26"}}\n'
        b"\n"
    )
    assert _last_sse_message(body)["id"] == 2


def test_a_garbage_sse_body_is_not_a_message():
    assert _last_sse_message(b"data: not-json\n\n") is None


def test_an_rpc_error_is_surfaced():
    from gpustack.server.mcp_client import _extract_result

    with pytest.raises(McpClientError, match="no such tool"):
        _extract_result({"error": {"message": "no such tool"}})
