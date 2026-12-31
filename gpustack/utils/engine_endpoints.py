"""Local addressing and request paths of vLLM engines that run native Sleep."""

import ipaddress
import posixpath
import re
from typing import Optional
from urllib.parse import unquote

from gpustack.utils.command import find_bool_parameter, find_last_parameter


def loopback_host(value: Optional[str]) -> Optional[str]:
    """Return the canonical loopback address of a configured host."""
    if not value:
        return None
    if value == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return None
    return str(address) if address.is_loopback else None


def restricts_engine_paths(instance) -> bool:
    """Whether GPUStack enabled vLLM's development endpoints for Sleep."""
    return bool(
        find_bool_parameter(
            getattr(instance, "injected_backend_parameters", None) or [],
            "enable-sleep-mode",
            last_wins=True,
        )
    )


def sleep_loopback_host(instance) -> Optional[str]:
    """The loopback binding recorded for a native vLLM Sleep launch."""
    if not restricts_engine_paths(instance):
        return None
    return loopback_host(
        find_last_parameter(instance.injected_backend_parameters, ["host"])
    )


def local_engine_host(instance) -> Optional[str]:
    """The address for Worker-to-engine HTTP, using the performed launch."""
    return sleep_loopback_host(instance) or getattr(instance, "worker_ip", None)


# Inference and read-only discovery routes. Keep this explicit so a new endpoint
# in an engine's versioned API needs to be reviewed before it becomes public.
_OPENAI_PATHS = frozenset(
    {
        "chat/completions",
        "completions",
        "responses",
        "embeddings",
        "audio/speech",
        "audio/transcriptions",
        "audio/translations",
        "images/generations",
        "images/edits",
        "images/variations",
        "moderations",
        "score",
        "rerank",
        "pooling",
        "classify",
        "models",
        "videos",
        "videos/sync",
        "systemone",
        "messages",
        "messages/count_tokens",
        "complete",
        "generate",
    }
)
_ROOT_PATHS = frozenset(
    {"tokenize", "detokenize", "health", "version", "metrics", "ping", "invocations"}
    | set(_OPENAI_PATHS)
)
_VLLM_INFERENCE_PATHS = frozenset(
    {"v1/chat/completions/batch", "cohere/v2/chat", "v2/embed"}
)
_RESOURCE_ID = r"[A-Za-z0-9_.:-]+"
_RESOURCE_PATH = re.compile(
    rf"v[12]/(?:(?:videos|responses)/{_RESOURCE_ID}(?:/content)?|models/{_RESOURCE_ID})"
    rf"|v1/responses/{_RESOURCE_ID}/cancel"
)
_VENDOR_PATH = re.compile(r"(?:inference|cohere)/(?:v[12]/)?")
ENGINE_PRIVATE_SEGMENTS = frozenset(
    {"pause", "resume", "abort_requests", "update_weights", "checkpoint"}
)


def is_engine_private_path(path: str) -> bool:
    """Management route families used by current native engines."""
    normal = posixpath.normpath("/" + unquote(path.split("?", 1)[0]).lstrip("/"))
    return normal.lower().split("/", 2)[1] in ENGINE_PRIVATE_SEGMENTS


def is_public_engine_path(path: str) -> bool:
    """Check the decoded Worker forwarding path against known vLLM APIs."""
    normalized = path.removeprefix("/")
    if not normalized or "%" in normalized or "\\" in normalized:
        return False
    # Route the very path we authorize, leaving no alternate interpretation of
    # repeated slashes, dot segments or an encoded second delimiter.
    if any(part in ("", ".", "..") for part in normalized.split("/")):
        return False
    if normalized in _ROOT_PATHS or normalized in _VLLM_INFERENCE_PATHS:
        return True
    prefix, _, remainder = normalized.partition("/")
    if prefix in ("v1", "v2", "v1-openai"):
        return remainder in _OPENAI_PATHS or bool(_RESOURCE_PATH.fullmatch(normalized))
    vendor = _VENDOR_PATH.match(normalized)
    return vendor is not None and normalized[vendor.end() :] in _OPENAI_PATHS
