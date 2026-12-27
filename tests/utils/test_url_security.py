"""Unit tests for unified URL and SSRF validation primitives."""

import asyncio
import ipaddress
import socket

import httpx
import pytest

from gpustack.utils.url_security import (
    CredentialsInURLError,
    SafeWorkerResolver,
    URLSecurityError,
    allow_proxy_target,
    async_check_host_addresses,
    disallowed_ip_reason,
    extract_effective_ips,
    make_ssrf_request_hook,
    normalize_ip_address,
    validate_host_address,
    validate_http_url,
    validate_port,
    validate_resolved_addresses,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://10.0.0.5:8080/path?q=1#frag",
        "https://[::1]:443/health",
    ],
)
def test_validate_http_url_accepts_valid_urls(url):
    parsed = validate_http_url(url)
    assert parsed.hostname is not None


@pytest.mark.parametrize(
    "url,kwargs",
    [
        ("", {}),
        ("file:///etc/passwd", {}),
        ("gopher://127.0.0.1:6379/_INFO", {}),
        ("javascript:alert(1)", {}),
        ("https:///missing-host", {}),
        ("https://user:pass@example.com/path", {}),
        ("https://user@example.com/path", {}),
        ("https://example.com/a b", {}),
        ("https://example.com/a\r\nX-Injected: 1", {}),
        ("https://example.com/a\x00b", {}),
        ("https://example.com:99999/path", {}),
        ("https://example.com:0/path", {}),
        ("https://example.com/base?foo=1", {"allow_query": False}),
        ("https://example.com/base?", {"allow_query": False}),
        ("https://example.com/base#sec", {"allow_fragment": False}),
        ("https://example.com/base#", {"allow_fragment": False}),
        ("https://example.com/" + "a" * 300, {"max_length": 64}),
    ],
)
def test_validate_http_url_rejects_unsafe_inputs(url, kwargs):
    with pytest.raises(URLSecurityError):
        validate_http_url(url, **kwargs)


def test_validate_http_url_credentials_subclass_and_no_secret_echo():
    with pytest.raises(CredentialsInURLError):
        validate_http_url("https://user:topsecret@example.com/path")

    # NFKC-invalid hostname in a credential-bearing URL must not echo the password.
    secret = "super-secret-password-123"
    with pytest.raises(URLSecurityError) as exc_info:
        validate_http_url(f"https://user:{secret}@example\u2100.com/path")
    assert secret not in str(exc_info.value)


def test_normalize_and_extract_effective_ips_unwraps_ipv6_embeddings():
    assert normalize_ip_address("fe80::1%eth0") == ipaddress.ip_address("fe80::1")
    assert normalize_ip_address("[::ffff:169.254.169.254]") == ipaddress.IPv4Address(
        "169.254.169.254"
    )
    assert extract_effective_ips("::ffff:127.0.0.1") == (
        ipaddress.IPv4Address("127.0.0.1"),
    )
    # 6to4 encoding of 169.254.169.254 (0xa9fe:a9fe) includes embedded IPv4.
    sixtofour = extract_effective_ips("2002:a9fe:a9fe::1")
    assert ipaddress.IPv4Address("169.254.169.254") in sixtofour
    # Teredo prefix 2001:0000::/32 carries server and client IPv4s.
    teredo = extract_effective_ips("2001:0000:4136:e378:8000:63bf:3fff:fdd2")
    assert len(teredo) == 3
    # RFC 6052 well-known NAT64 prefix carries an embedded IPv4 in the low 32 bits.
    nat64_wk = extract_effective_ips("64:ff9b::169.254.169.254")
    assert ipaddress.IPv4Address("169.254.169.254") in nat64_wk
    # RFC 8215 local-use /48 uses variable prefix lengths (e.g., 8.8.8.8 encoded
    # at /48 has trailing zero bits) and must not be low-32-bit decoded as 0.0.0.0.
    nat64_local = extract_effective_ips("64:ff9b:1:808:8:800::")
    assert nat64_local == (ipaddress.IPv6Address("64:ff9b:1:808:8:800::"),)
    assert disallowed_ip_reason("64:ff9b:1:808:8:800::") is None


@pytest.mark.parametrize(
    "address",
    [
        "169.254.169.254",
        "169.254.170.2",
        "fe80::1",
        "fe80::1%en0",
        "fd00:ec2::254",
        "100.100.100.200",
        "192.0.0.192",
        "::ffff:169.254.169.254",
        "::ffff:a9fe:a9fe",
        "::ffff:100.100.100.200",
        "2002:a9fe:a9fe::1",
        "64:ff9b::169.254.169.254",
        "0.0.0.0",
        "::",
        "::ffff:0.0.0.0",
        "224.0.0.1",
        "ff02::1",
        "not-an-ip",
    ],
)
def test_disallowed_ip_reason_blocks_metadata_unspecified_multicast_by_default(address):
    assert disallowed_ip_reason(address) is not None


@pytest.mark.parametrize(
    "address",
    [
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.10",
        "100.64.0.1",
        "127.0.0.1",
        "::1",
        "::ffff:10.0.0.1",
        "::ffff:127.0.0.1",
        "fc00::1",
    ],
)
def test_disallowed_ip_reason_strict_public_blocks_private_cgnat_and_loopback(address):
    # Internal-ok default allows RFC1918/loopback while blocking metadata.
    assert disallowed_ip_reason(address) is None
    # Strict public mode blocks all private, CGNAT, and loopback addresses.
    assert (
        disallowed_ip_reason(address, block_private=True, block_loopback=True)
        is not None
    )


def test_disallowed_ip_reason_policy_flags_are_independent():
    # block_private=True must not override block_loopback=False / block_metadata=False /
    # block_unspecified=False.
    assert (
        disallowed_ip_reason("127.0.0.1", block_private=True, block_loopback=False)
        is None
    )
    assert disallowed_ip_reason("::1", block_private=True, block_loopback=False) is None
    assert (
        disallowed_ip_reason(
            "169.254.169.254", block_metadata=False, block_private=True
        )
        is None
    )
    assert (
        disallowed_ip_reason("0.0.0.0", block_unspecified=False, block_private=True)
        is None
    )
    assert disallowed_ip_reason("64:ff9b:1::10.0.0.1", block_private=True) is not None


def test_validate_resolved_addresses_rejects_mixed_public_and_metadata():
    with pytest.raises(URLSecurityError, match="169.254.169.254"):
        validate_resolved_addresses(
            "dual.example.com",
            ["93.184.216.34", "::ffff:169.254.169.254"],
        )


@pytest.mark.asyncio
async def test_async_check_host_addresses_dns_error_policy(monkeypatch):
    async def fail_dns(host, port):
        raise socket.gaierror("NXDOMAIN")

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fail_dns)

    with pytest.raises(URLSecurityError, match="could not be resolved"):
        await async_check_host_addresses(
            "missing.invalid", fail_closed_on_dns_error=True
        )

    # Fail-open mode returns cleanly when a proxy will resolve externally.
    await async_check_host_addresses("missing.invalid", fail_closed_on_dns_error=False)

    # Literal IP hosts are always validated directly, even when local DNS fails
    # and fail_closed_on_dns_error=False.
    for literal in (
        "fd00:ec2::254",
        "[fd00:ec2::254]",
        "::ffff:169.254.169.254",
        "fe80::1%eth0",
        "fe80::1%25eth0",
        "64:ff9b::169.254.169.254",
    ):
        with pytest.raises(URLSecurityError):
            await async_check_host_addresses(literal, fail_closed_on_dns_error=False)


@pytest.mark.asyncio
async def test_ssrf_request_hook_blocks_redirect_into_metadata_or_private(monkeypatch):
    answers = {
        "public.example.com": "93.184.216.34",
        "mapped-imds.example.com": "::ffff:169.254.169.254",
        "internal.example.com": "10.0.0.5",
    }

    async def fake_getaddrinfo(host, port):
        ip = answers.get(host)
        if ip is None:
            raise socket.gaierror("unknown")
        return [(0, 0, 0, "", (ip, 0))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", fake_getaddrinfo)

    seen_hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "public.example.com":
            target = request.url.params.get("to", "mapped-imds.example.com")
            return httpx.Response(302, headers={"Location": f"https://{target}/secret"})
        return httpx.Response(200, text="ok")

    hook = make_ssrf_request_hook(block_metadata=True, block_private=True)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        event_hooks={"request": [hook]},
    ) as client:
        with pytest.raises(URLSecurityError, match="cloud metadata"):
            await client.get("https://public.example.com/?to=mapped-imds.example.com")
        assert seen_hosts == ["public.example.com"]

        seen_hosts.clear()
        with pytest.raises(URLSecurityError, match="private or internal"):
            await client.get("https://public.example.com/?to=internal.example.com")
        assert seen_hosts == ["public.example.com"]

        # Embedded credentials in a request URL are rejected before dialing.
        seen_hosts.clear()
        with pytest.raises(URLSecurityError, match="credentials"):
            await client.get("https://user:secret@public.example.com/")
        assert seen_hosts == []


@pytest.mark.parametrize(
    "host",
    [
        "10.0.0.5",
        "172.16.0.10",
        "192.168.1.20",
        "203.0.113.10",
        "fd00::10",
        "2001:db8::5",
        "worker.example.com",
        "worker.example.com.",
        "gpu-node-01",
        "gpustack_worker",
        "worker-0.cluster.local",
    ],
)
def test_validate_host_address_accepts_safe_hosts(host):
    assert validate_host_address(host) == host


@pytest.mark.parametrize(
    "host",
    [
        "",
        " ",
        "10.0.0.5 ",
        "10.0.0.5\r\n",
        "127.0.0.1",
        "127.0.0.2",
        "::1",
        "::ffff:127.0.0.1",
        "64:ff9b::127.0.0.1",
        "2002:7f00:0001::1",
        "localhost",
        "LOCALHOST.",
        "api.localhost",
        "127.1",
        "2130706433",
        "0177.0.0.1",
        "0x7f000001",
        "0x7f.0x0.0x0.0x1",
        "169.254.169.254",
        "::ffff:169.254.169.254",
        "fe80::1",
        "fe80::1%eth0",
        "fd00:ec2::254",
        "100.100.100.200",
        "192.0.0.192",
        "0.0.0.0",
        "::",
        "224.0.0.1",
        "ff02::1",
        "127.0.0.1:15000/config_dump#",
        "10.0.0.5:10150",
        "10.0.0.5/path",
        "10.0.0.5?foo=bar",
        "10.0.0.5#frag",
        "user@10.0.0.5",
        "[fd00::10]",
        "10.0.0.5\\evil",
        "a" * 254,
        "bad..host",
        "-leading-hyphen",
    ],
)
def test_validate_host_address_rejects_unsafe_hosts(host):
    with pytest.raises(URLSecurityError):
        validate_host_address(host)


def test_validate_port_bounds_and_disabled_sentinel():
    assert validate_port(1) == 1
    assert validate_port(10150) == 10150
    assert validate_port(65535) == 65535
    assert validate_port(-1, allow_disabled_sentinel=True) == -1

    for bad in (0, -1, -2, 65536, True, False, "10150"):
        with pytest.raises(URLSecurityError):
            validate_port(bad)
    for bad in (0, -2, 65536, True):
        with pytest.raises(URLSecurityError):
            validate_port(bad, allow_disabled_sentinel=True)


@pytest.mark.asyncio
async def test_safe_worker_resolver_enforces_policy_and_scoped_proxy_allowance():
    answers = {
        "worker.internal": [
            {"hostname": "worker.internal", "host": "10.0.0.5", "port": 10150}
        ],
        "rebind.example": [
            {"hostname": "rebind.example", "host": "127.0.0.1", "port": 15000}
        ],
        "imds.example": [
            {"hostname": "imds.example", "host": "169.254.169.254", "port": 80}
        ],
        "127.0.0.1": [{"hostname": "127.0.0.1", "host": "127.0.0.1", "port": 30079}],
    }

    class _FakeInner:
        async def resolve(self, host, port=0, family=socket.AF_INET):
            return [
                {**entry, "port": port, "family": family, "proto": 0, "flags": 0}
                for entry in answers[host]
            ]

        async def close(self):
            return None

    resolver = SafeWorkerResolver(resolver=_FakeInner())
    ok = await resolver.resolve("worker.internal", 10150)
    assert ok[0]["host"] == "10.0.0.5"

    for host, port in (
        ("rebind.example", 15000),
        ("imds.example", 80),
        ("127.0.0.1", 30079),
    ):
        with pytest.raises(OSError):
            await resolver.resolve(host, port)

    # Scoped proxy allowance permits only the exact local tunnel proxy endpoint.
    with allow_proxy_target("http://127.0.0.1:30079"):
        proxied = await resolver.resolve("127.0.0.1", 30079)
        assert proxied[0]["host"] == "127.0.0.1"
        with pytest.raises(OSError):
            await resolver.resolve("127.0.0.1", 15000)

    with pytest.raises(OSError):
        await resolver.resolve("127.0.0.1", 30079)
