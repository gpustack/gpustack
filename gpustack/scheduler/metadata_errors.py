"""Classify model metadata failures without caching temporary outages."""

import re
from typing import Optional

import httpx
import httpx2
import requests

from gpustack.server.worker_selector import WorkerPathCheckError


class VLLMBackendUnavailable(ConnectionError):
    """The version command could not be checked against the backend catalog."""


class _GGUFMetadataUnavailable(ConnectionError):
    """A sanitized diagnostic constructed by the parser adapter."""


def _retryable_http_status(status: int) -> bool:
    return status in (408, 429) or 500 <= status < 600


def _gguf_transport_failure(detail: str) -> bool:
    # Range GETs happen after the file is open. The parser wraps the raw
    # HTTP status in a read error (e.g. "read magic: 503 Service Unavailable").
    # Servers may omit the reason phrase. A byte count is not a response.
    if match := re.search(
        r"\bread [^:\r\n]+: ([0-9]{3})(?: (?!bytes?\b)[a-z][^:\r\n]*)?$",
        detail.rstrip(),
    ):
        return _retryable_http_status(int(match.group(1)))
    if "open http file" in detail or re.search(
        r'\bread [^:\n]+: get "https?://', detail
    ):
        if match := re.search(r"\bstatus(?: code)? ([0-9]{3})\b", detail):
            return _retryable_http_status(int(match.group(1)))
    elif not re.search(r"\bread [^:\r\n]+:", detail):
        return False
    # Only connection-level EOF is transient. A truncated GGUF can also
    # report EOF while parsing its contents.
    if re.search(
        r'\b(?:do (?:head|get) request|get "https?://[^"\n]+"): (?:.*: )?(?:unexpected )?eof\s*$',
        detail,
        re.MULTILINE,
    ):
        return True
    return any(
        signal in detail
        for signal in (
            "i/o timeout",
            "context deadline exceeded",
            "connection refused",
            "connection reset by peer",
            "network is unreachable",
            "no such host",
            "tls handshake timeout",
        )
    )


def gguf_parser_error(output: bytes) -> Exception:
    """Keep parser network diagnostics out of responses and scheduler logs."""
    detail = output.decode(errors="replace")
    if _gguf_transport_failure(detail.lower()):
        return _GGUFMetadataUnavailable("Unable to fetch GGUF metadata. Please retry.")
    if re.search(r"https?://|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", detail, re.I):
        return RuntimeError("Unable to fetch GGUF metadata.")
    return RuntimeError(detail or "GGUF parser failed.")


def _retryable_modelscope_error(error: BaseException) -> bool:
    # ModelScope <1.38 uses requests directly and has no modelscope_hub.
    try:
        from modelscope_hub.errors import APIError, ServerError
    except ImportError:
        return False

    if not isinstance(error, APIError):
        return False
    if error.status_code is None:
        # Exhausting the SDK's HTTP retries raises a statusless ServerError.
        return isinstance(error, ServerError)
    return _retryable_http_status(error.status_code)


def transient_metadata_error(error: Exception) -> Optional[Exception]:
    """Recognize transient hub failures even when a config reader wraps them."""
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(
            current,
            (WorkerPathCheckError, _GGUFMetadataUnavailable, VLLMBackendUnavailable),
        ):
            return current
        if _retryable_modelscope_error(current):
            return ConnectionError("Unable to fetch ModelScope metadata. Please retry.")
        # Hub exceptions and their wrappers can contain signed download URLs.
        status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(
            current,
            (
                TimeoutError,
                ConnectionError,
                httpx.TransportError,
                httpx2.TransportError,
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.RetryError,
            ),
        ) or (isinstance(status, int) and _retryable_http_status(status)):
            return ConnectionError("Unable to fetch model metadata. Please retry.")
        current = current.__cause__ or current.__context__
    return None
