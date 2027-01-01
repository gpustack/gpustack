from typing import Dict, Iterable, Mapping, Optional, Set

# Caller credential headers that must never be relayed across trust boundaries.
CREDENTIAL_REQUEST_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "x-hi-original-auth",
    }
)

# Standard RFC 9110 hop-by-hop headers.
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

GPUSTACK_INTERNAL_HEADER_PREFIX = "x-gpustack-"


def connection_header_tokens(headers: Mapping[str, str]) -> Set[str]:
    """Return lowercased header names nominated by any ``Connection`` header."""
    tokens: Set[str] = set()
    getlist = getattr(headers, "getlist", None)
    getall = getattr(headers, "getall", None)
    if callable(getlist):
        values = getlist("connection")
    elif callable(getall):
        values = getall("connection", [])
    else:
        values = [
            value for key, value in headers.items() if key.lower() == "connection"
        ]
    for raw in values:
        for token in raw.split(","):
            name = token.strip().lower()
            if name:
                tokens.add(name)
    return tokens


def filter_proxy_request_headers(
    headers: Mapping[str, str],
    *,
    extra_excluded: Optional[Iterable[str]] = None,
    strip_internal_prefix: bool = True,
    allowed_internal_headers: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    """Return request headers safe to forward to an upstream hop.

    Drops caller credentials, RFC 9110 hop-by-hop headers (including headers
    named in ``Connection``), and optionally ``X-GPUStack-*`` internal headers
    except those explicitly listed in ``allowed_internal_headers``.
    """
    excluded: Set[str] = set(CREDENTIAL_REQUEST_HEADERS) | set(HOP_BY_HOP_HEADERS)
    excluded.update(connection_header_tokens(headers))
    if extra_excluded:
        excluded.update(name.lower() for name in extra_excluded)

    allowed_internal = (
        {name.lower() for name in allowed_internal_headers}
        if allowed_internal_headers
        else set()
    )

    result: Dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower in excluded:
            continue
        if (
            strip_internal_prefix
            and lower.startswith(GPUSTACK_INTERNAL_HEADER_PREFIX)
            and lower not in allowed_internal
        ):
            continue
        result[key] = value
    return result
