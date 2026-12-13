"""IPv4/IPv6 host and authority helpers for websocket_proxy."""

from typing import Optional, Tuple, Union
from urllib.parse import urlsplit


def strip_brackets(host: str) -> str:
    """Strip surrounding RFC 3986 square brackets from an IPv6 literal."""
    if host and host.startswith("[") and host.endswith("]"):
        return host[1:-1]
    return host


def format_host(host: str) -> str:
    """Wrap bare IPv6 literals in ``[...]`` while leaving IPv4/DNS/bracketed hosts unchanged."""
    if not host:
        return host
    bare = strip_brackets(host)
    if ":" in bare and "%" in bare:
        bare = bare.split("%", 1)[0]
    return f"[{bare}]" if ":" in bare else bare


def join_host_port(host: str, port: Union[int, str]) -> str:
    """Combine ``host`` and ``port`` into ``host:port`` or ``[ipv6]:port``."""
    return f"{format_host(host)}:{port}"


def split_authority(
    authority: str, default_port: Optional[int] = None
) -> Tuple[Optional[str], Optional[int]]:
    """Parse RFC 3986 ``host[:port]`` or ``[ipv6][:port]`` into ``(bare_host, port)``.

    Unbracketed multi-colon strings (such as ``::1:443`` or ``2001:db8::1:8080``)
    are syntactically ambiguous between a bare 128-bit IPv6 literal and an
    unbracketed ``ipv6:port`` pair, which is why RFC 3986 and RFC 9110 require
    square brackets around IPv6 literals in HTTP authorities. Reject unbracketed
    multi-colon inputs with ``ValueError`` so callers fail closed instead of
    routing to a misparsed host/port.
    """
    if not authority:
        return None, default_port
    if authority.count(":") > 1 and not authority.startswith("["):
        raise ValueError(
            f"IPv6 literal in authority must be enclosed in brackets: {authority}"
        )
    parsed = urlsplit(f"//{authority}")
    if (
        parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"Invalid authority: {authority}")
    return parsed.hostname, parsed.port if parsed.port is not None else default_port
