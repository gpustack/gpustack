"""Unified URL and SSRF validation primitives.

Centralizes URL structural validation, IPv4/IPv6 address normalization
(including IPv4-mapped, 6to4, and Teredo IPv6 unwrapping), cloud metadata and
internal-network filtering, and per-hop ``httpx`` redirect hooks so outbound
HTTP callers do not hand-roll inconsistent checks.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import ipaddress
import re
import socket
from typing import (
    TYPE_CHECKING,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)
from urllib.parse import ParseResult, urlparse

if TYPE_CHECKING:
    import aiohttp
    import httpx


IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?$")
_HEX_LITERAL_RE = re.compile(r"^0[xX][0-9A-Fa-f]+$")
_DISALLOWED_HOST_CHARS = frozenset("/?#@[]\\%")
_ALLOWED_PROXY_ENDPOINT: ContextVar[Optional[Tuple[str, int]]] = ContextVar(
    "_allowed_proxy_endpoint", default=None
)

# Cloud instance-metadata and link-local address ranges that must never be
# targeted by user-influenced outbound requests.
_CLOUD_METADATA_NETWORKS: Tuple[
    Union[ipaddress.IPv4Network, ipaddress.IPv6Network], ...
] = (
    # IPv4 link-local (AWS, GCP, Azure, DigitalOcean IMDS: 169.254.169.254).
    ipaddress.ip_network("169.254.0.0/16"),
    # IPv6 link-local.
    ipaddress.ip_network("fe80::/10"),
    # AWS EC2 IMDSv2 IPv6 endpoint.
    ipaddress.ip_network("fd00:ec2::254/128"),
    # Alibaba Cloud ECS metadata endpoint.
    ipaddress.ip_network("100.100.100.200/32"),
    # Oracle Cloud metadata endpoint.
    ipaddress.ip_network("192.0.0.192/32"),
)

# RFC 6598 Shared Address Space (CGNAT), commonly used in cloud VPCs and
# overlay networks alongside RFC 1918 private space.
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

# RFC 6052 Well-Known NAT64 prefix carrying an embedded IPv4 address in the
# low 32 bits. Local-use 64:ff9b:1::/48 (RFC 8215) supports variable prefix
# lengths whose low 32 bits are not guaranteed to be an IPv4 address.
_NAT64_WELL_KNOWN_PREFIX = ipaddress.ip_network("64:ff9b::/96")


class URLSecurityError(ValueError):
    """Raised when a URL or its resolved destination fails security validation."""


class CredentialsInURLError(URLSecurityError):
    """Raised when a URL embeds userinfo credentials where disallowed."""


def validate_http_url(
    url: str,
    *,
    allowed_schemes: Tuple[str, ...] = ("http", "https"),
    allow_credentials: bool = False,
    allow_query: bool = True,
    allow_fragment: bool = True,
    allow_port_zero: bool = False,
    max_length: Optional[int] = 2048,
) -> ParseResult:
    """Validate URL syntax, transport scheme, length, and embedded credentials.

    Args:
        url: Candidate URL string.
        allowed_schemes: Lowercase scheme names permitted for this caller.
        allow_credentials: Whether userinfo (``user:pass@``) is permitted.
        allow_query: Whether a query string (``?``) is permitted.
        allow_fragment: Whether a fragment (``#``) is permitted.
        allow_port_zero: Whether explicit ``:0`` port is permitted.
        max_length: Optional maximum character length.

    Returns:
        The parsed ``urllib.parse.ParseResult``.

    Raises:
        CredentialsInURLError: If embedded credentials are present and disallowed.
        URLSecurityError: If any other validation check fails.
    """
    if not isinstance(url, str) or not url:
        raise URLSecurityError("URL must be a non-empty string")
    if max_length is not None and len(url) > max_length:
        raise URLSecurityError(f"URL must be at most {max_length} characters")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise URLSecurityError("URL must not contain whitespace or control characters")

    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        # Return a static error message so urlparse exceptions on malformed or
        # NFKC-invalid authorities cannot echo embedded credentials.
        raise URLSecurityError("Invalid URL") from None

    scheme = (parsed.scheme or "").lower()
    if scheme not in allowed_schemes:
        schemes_label = "/".join(allowed_schemes)
        raise URLSecurityError(f"URL must use an allowed scheme ({schemes_label})")
    if not parsed.hostname:
        raise URLSecurityError("URL must include a host")
    if not allow_port_zero and port == 0:
        raise URLSecurityError("URL port must not be 0")
    if not allow_credentials and (
        parsed.username is not None or parsed.password is not None
    ):
        raise CredentialsInURLError("URL must not embed credentials")
    if not allow_query and (parsed.query or "?" in url):
        raise URLSecurityError("URL must not include a query string")
    if not allow_fragment and (parsed.fragment or "#" in url):
        raise URLSecurityError("URL must not include a fragment")

    return parsed


def validate_host_address(
    host: str,
    *,
    field_name: str = "host",
    block_metadata: bool = True,
    block_private: bool = False,
    block_loopback: bool = True,
    block_unspecified: bool = True,
    block_multicast: bool = True,
    block_reserved: bool = False,
) -> str:
    """Validate that ``host`` is a bare IP literal or safe DNS hostname.

    Rejects URL delimiters (path, query, fragment, userinfo, port, brackets,
    and zone IDs), whitespace/control characters, non-canonical numeric IPv4
    spellings, and IP literals or loopback names disallowed by the policy.
    """
    if not isinstance(host, str) or not host:
        raise URLSecurityError(f"{field_name} must be a non-empty string")
    if len(host) > 253:
        raise URLSecurityError(f"{field_name} must be at most 253 characters")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in host):
        raise URLSecurityError(
            f"{field_name} must not contain whitespace or control characters"
        )
    if any(ch in _DISALLOWED_HOST_CHARS for ch in host):
        raise URLSecurityError(f"{field_name} contains disallowed characters")

    try:
        ipaddress.ip_address(host)
    except ValueError:
        is_literal_ip = False
    else:
        is_literal_ip = True

    if is_literal_ip:
        reason = disallowed_ip_reason(
            host,
            block_metadata=block_metadata,
            block_private=block_private,
            block_loopback=block_loopback,
            block_unspecified=block_unspecified,
            block_multicast=block_multicast,
            block_reserved=block_reserved,
        )
        if reason is not None:
            raise URLSecurityError(f"{field_name} is not allowed ({reason})")
        return host

    if ":" in host:
        raise URLSecurityError(f"{field_name} must not include a port or colon")

    normalized = host[:-1] if host.endswith(".") else host
    if not normalized:
        raise URLSecurityError(f"{field_name} is not a valid host")

    labels = normalized.split(".")
    if any(not _HOST_LABEL_RE.match(label) for label in labels):
        raise URLSecurityError(f"{field_name} is not a valid host")

    if labels[-1].isdigit() or all(
        _HEX_LITERAL_RE.match(label) or label.isdigit() for label in labels
    ):
        raise URLSecurityError(f"{field_name} is not a valid host")

    if block_loopback:
        lower_host = normalized.lower()
        if lower_host == "localhost" or lower_host.endswith(".localhost"):
            raise URLSecurityError(f"{field_name} is not allowed (loopback address)")

    return host


def validate_port(
    port: int,
    *,
    field_name: str = "port",
    allow_disabled_sentinel: bool = False,
) -> int:
    """Validate that ``port`` is a valid TCP/UDP port in 1..65535."""
    if isinstance(port, bool) or not isinstance(port, int):
        raise URLSecurityError(f"{field_name} must be an integer")
    if allow_disabled_sentinel and port == -1:
        return port
    if port < 1 or port > 65535:
        raise URLSecurityError(f"{field_name} must be between 1 and 65535")
    return port


def normalize_ip_address(raw: str) -> IPAddress:
    """Parse an IP literal, stripping IPv6 zone IDs and unwrapping IPv4-mapped IPv6.

    Args:
        raw: IP address string (optionally containing an IPv6 ``%zone`` suffix).

    Returns:
        An ``IPv4Address`` or ``IPv6Address`` with ``::ffff:a.b.c.d`` unwrapped
        to its ``IPv4Address`` counterpart.
    """
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    ip = ipaddress.ip_address(cleaned)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def extract_effective_ips(raw: str) -> Tuple[IPAddress, ...]:
    """Return every effective IP represented by ``raw``, including embedded IPv4s.

    Unwraps IPv4-mapped IPv6 (``::ffff:169.254.169.254``), 6to4
    (``2002:a9fe:a9fe::1``), Teredo, and RFC 6052 well-known NAT64
    (``64:ff9b::/96``) addresses so embedded IPv4 targets cannot bypass IPv4
    metadata, loopback, or private-range checks.
    """
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    ip = ipaddress.ip_address(cleaned)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return (ip.ipv4_mapped,)
        embedded: list[IPAddress] = [ip]
        if ip.sixtofour is not None:
            embedded.append(ip.sixtofour)
        if ip.teredo is not None:
            embedded.extend(ip.teredo)
        if ip in _NAT64_WELL_KNOWN_PREFIX:
            embedded.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        return tuple(embedded)
    return (ip,)


def is_metadata_ip(ip: IPAddress) -> bool:
    """Return True if ``ip`` falls in a link-local or cloud metadata range."""
    if ip.is_link_local:
        return True
    return any(
        ip.version == net.version and ip in net for net in _CLOUD_METADATA_NETWORKS
    )


def is_private_or_internal_ip(ip: IPAddress) -> bool:
    """Return True if ``ip`` is private (RFC 1918 / ULA) or CGNAT (100.64.0.0/10).

    Excludes loopback, link-local, unspecified, and multicast ranges so callers
    can toggle ``block_loopback``, ``block_metadata``, ``block_unspecified``,
    and ``block_multicast`` independently of ``block_private``.
    """
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        return False
    if ip.is_private:
        return True
    return ip.version == 4 and ip in _CGNAT_NETWORK


def disallowed_ip_reason(
    raw: str,
    *,
    block_metadata: bool = True,
    block_private: bool = False,
    block_loopback: bool = False,
    block_unspecified: bool = True,
    block_multicast: bool = True,
    block_reserved: bool = False,
) -> Optional[str]:
    """Return a human-readable rejection reason if ``raw`` violates policy, else None."""
    try:
        effective_ips = extract_effective_ips(raw)
    except ValueError:
        return "invalid IP address"

    for ip in effective_ips:
        if block_metadata and is_metadata_ip(ip):
            return "link-local or cloud metadata address"
        if block_unspecified and ip.is_unspecified:
            return "unspecified address"
        if block_loopback and ip.is_loopback:
            return "loopback address"
        if block_private and is_private_or_internal_ip(ip):
            return "private or internal address"
        if block_multicast and ip.is_multicast:
            return "multicast address"
        if block_reserved and ip.is_reserved:
            return "reserved address"
    return None


def validate_resolved_addresses(
    host: str,
    addresses: Iterable[str],
    *,
    block_metadata: bool = True,
    block_private: bool = False,
    block_loopback: bool = False,
    block_unspecified: bool = True,
    block_multicast: bool = True,
    block_reserved: bool = False,
) -> None:
    """Raise ``URLSecurityError`` if any resolved address for ``host`` is disallowed."""
    for address in addresses:
        reason = disallowed_ip_reason(
            address,
            block_metadata=block_metadata,
            block_private=block_private,
            block_loopback=block_loopback,
            block_unspecified=block_unspecified,
            block_multicast=block_multicast,
            block_reserved=block_reserved,
        )
        if reason is not None:
            raise URLSecurityError(
                f"{host} resolves to {address}, which is blocked ({reason})"
            )


async def async_resolve_host_addresses(
    host: str,
    *,
    block_metadata: bool = True,
    block_private: bool = False,
    block_loopback: bool = False,
    block_unspecified: bool = True,
    block_multicast: bool = True,
    block_reserved: bool = False,
    fail_closed_on_dns_error: bool = True,
) -> Tuple[str, ...]:
    """Resolve ``host`` asynchronously, verify every address, and return validated IPs."""
    if not host:
        raise URLSecurityError("URL must include a host")
    lookup_host = host[1:-1] if host.startswith("[") and host.endswith("]") else host

    # Validate literal IP hosts directly before DNS resolution so IPv6 literals
    # or scoped addresses cannot bypass policy when local getaddrinfo fails and
    # fail_closed_on_dns_error=False.
    try:
        extract_effective_ips(lookup_host)
    except ValueError:
        is_literal_ip = False
    else:
        is_literal_ip = True

    if is_literal_ip:
        validate_resolved_addresses(
            lookup_host,
            (lookup_host,),
            block_metadata=block_metadata,
            block_private=block_private,
            block_loopback=block_loopback,
            block_unspecified=block_unspecified,
            block_multicast=block_multicast,
            block_reserved=block_reserved,
        )
        return (lookup_host,)

    try:
        infos = await asyncio.get_running_loop().getaddrinfo(lookup_host, None)
    except (socket.gaierror, OSError, UnicodeError):
        if fail_closed_on_dns_error:
            raise URLSecurityError(
                f"Host {lookup_host!r} could not be resolved for SSRF verification"
            ) from None
        return ()

    resolved: List[str] = []
    seen = set()
    for info in infos:
        address = info[4][0]
        if address not in seen:
            seen.add(address)
            resolved.append(address)

    if not resolved and fail_closed_on_dns_error:
        raise URLSecurityError(
            f"Host {lookup_host!r} resolved to no addresses for SSRF verification"
        )

    validate_resolved_addresses(
        lookup_host,
        resolved,
        block_metadata=block_metadata,
        block_private=block_private,
        block_loopback=block_loopback,
        block_unspecified=block_unspecified,
        block_multicast=block_multicast,
        block_reserved=block_reserved,
    )
    return tuple(resolved)


async def async_check_host_addresses(
    host: str,
    *,
    block_metadata: bool = True,
    block_private: bool = False,
    block_loopback: bool = False,
    block_unspecified: bool = True,
    block_multicast: bool = True,
    block_reserved: bool = False,
    fail_closed_on_dns_error: bool = True,
) -> None:
    """Resolve ``host`` asynchronously and verify every address against SSRF policy."""
    await async_resolve_host_addresses(
        host,
        block_metadata=block_metadata,
        block_private=block_private,
        block_loopback=block_loopback,
        block_unspecified=block_unspecified,
        block_multicast=block_multicast,
        block_reserved=block_reserved,
        fail_closed_on_dns_error=fail_closed_on_dns_error,
    )


def make_ssrf_request_hook(
    *,
    allowed_schemes: Tuple[str, ...] = ("http", "https"),
    allow_credentials: bool = False,
    block_metadata: bool = True,
    block_private: bool = False,
    block_loopback: bool = False,
    block_unspecified: bool = True,
    block_multicast: bool = True,
    block_reserved: bool = False,
    fail_closed_on_dns_error: bool = True,
) -> Callable[[httpx.Request], Awaitable[None]]:
    """Build an ``httpx`` async request hook that enforces SSRF checks per redirect hop.

    Attach via ``httpx.AsyncClient(event_hooks={"request": [hook]})`` so every
    initial request and 3xx redirect target is re-validated for transport scheme,
    embedded credentials, and resolved destination IP addresses.

    Note:
        Pre-request DNS resolution in an ``httpx`` hook does not pin the
        validated IP into the underlying transport connection, so a residual
        DNS-rebinding TOCTOU window remains between validation and connection
        establishment. Callers requiring strict DNS-rebinding immunity must pair
        this policy with a connection-pinning transport or egress proxy.
    """

    async def _hook(request: httpx.Request) -> None:
        scheme = (request.url.scheme or "").lower()
        if scheme not in allowed_schemes:
            schemes_label = "/".join(allowed_schemes)
            raise URLSecurityError(
                f"Redirect or request scheme {scheme!r} is not allowed ({schemes_label})"
            )
        if not allow_credentials and (request.url.username or request.url.password):
            raise URLSecurityError("Request URL must not embed credentials")
        raw_host = request.url.raw_host.decode("ascii") if request.url.raw_host else ""
        host = raw_host or request.url.host
        await async_check_host_addresses(
            host,
            block_metadata=block_metadata,
            block_private=block_private,
            block_loopback=block_loopback,
            block_unspecified=block_unspecified,
            block_multicast=block_multicast,
            block_reserved=block_reserved,
            fail_closed_on_dns_error=fail_closed_on_dns_error,
        )

    return _hook


def _proxy_endpoint_from_url(proxy_url: Optional[str]) -> Optional[Tuple[str, int]]:
    if not proxy_url:
        return None
    try:
        parsed = urlparse(proxy_url)
        host = parsed.hostname
        if not host:
            return None
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if (parsed.scheme or "").lower() == "https" else 80
    return host.lower(), port


@contextmanager
def allow_proxy_target(proxy_url: Optional[str]) -> Iterator[None]:
    """Permit ``SafeWorkerResolver`` to connect to an explicit proxy hop in this task."""
    endpoint = _proxy_endpoint_from_url(proxy_url)
    if endpoint is None:
        yield
        return
    token = _ALLOWED_PROXY_ENDPOINT.set(endpoint)
    try:
        yield
    finally:
        _ALLOWED_PROXY_ENDPOINT.reset(token)


def create_worker_tcp_connector(**kwargs) -> "aiohttp.TCPConnector":
    """Build an ``aiohttp.TCPConnector`` that enforces worker SSRF checks at connect time."""
    import aiohttp

    return aiohttp.TCPConnector(
        resolver=SafeWorkerResolver(),
        use_dns_cache=False,
        **kwargs,
    )


def uses_safe_worker_resolver(client: object) -> bool:
    """Return True when ``client`` is wired with ``SafeWorkerResolver``."""
    connector = getattr(client, "connector", None)
    resolver = getattr(connector, "_resolver", None)
    return isinstance(resolver, SafeWorkerResolver)


class SafeWorkerResolver:
    """``aiohttp`` resolver that validates worker destinations at connection time.

    Validating inside ``resolve()`` binds the security check to the exact IP
    passed to ``create_connection()`` (preventing DNS rebinding), inherits
    ``aiohttp``'s connect/total timeouts, and surfaces failures as standard
    ``aiohttp.ClientConnectorError`` exceptions.
    """

    def __init__(self, resolver: Optional[object] = None):
        if resolver is None:
            from aiohttp.resolver import DefaultResolver

            resolver = DefaultResolver()
        self._resolver = resolver

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_INET,
    ) -> List[dict]:
        lookup_host = (
            host[1:-1] if host.startswith("[") and host.endswith("]") else host
        )
        allowed_proxy = _ALLOWED_PROXY_ENDPOINT.get()
        if allowed_proxy is not None and allowed_proxy == (lookup_host.lower(), port):
            return await self._resolver.resolve(host, port, family)

        # Validate literal IP targets before calling the underlying resolver so
        # scoped or embedded IPv6 literals cannot slip through.
        try:
            extract_effective_ips(lookup_host)
        except ValueError:
            is_literal_ip = False
        else:
            is_literal_ip = True

        if is_literal_ip:
            try:
                validate_resolved_addresses(
                    lookup_host,
                    (lookup_host,),
                    block_metadata=True,
                    block_private=False,
                    block_loopback=True,
                    block_unspecified=True,
                    block_multicast=True,
                )
            except URLSecurityError as exc:
                raise OSError(str(exc)) from exc

        results = await self._resolver.resolve(host, port, family)
        if not results:
            raise OSError(f"Host {lookup_host!r} resolved to no addresses")
        try:
            validate_resolved_addresses(
                lookup_host,
                (entry["host"] for entry in results),
                block_metadata=True,
                block_private=False,
                block_loopback=True,
                block_unspecified=True,
                block_multicast=True,
            )
        except URLSecurityError as exc:
            raise OSError(str(exc)) from exc
        return results

    async def close(self) -> None:
        await self._resolver.close()
