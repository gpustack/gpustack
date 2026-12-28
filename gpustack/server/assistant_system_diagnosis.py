"""Read platform health and compact system logs for assistant diagnostics."""

from typing import Optional

import httpx

from gpustack.observability.log_query import (
    LogService,
    LogSeverity,
)
from gpustack.server.assistant_diagnosis import ON_DEMAND_LOG_MAX_BYTES, clean_log_text
from gpustack.server.assistant_optimization import ReadJSON
from gpustack.utils.redaction import redact_text

_UNAVAILABLE_STATUSES = (502, 503, 504)
_LOG_FALLBACK = (
    "Use inspect_system_health for platform status, get_model_metrics for metrics, "
    "inspect_request_trace for request tracing, or get_model_instance_logs for "
    "serving logs. You can also ask the user to paste a redacted log excerpt."
)


async def fetch_system_health(*, read_json: ReadJSON) -> dict:
    """Return health counters and a small sample of unhealthy resources."""
    try:
        snapshot = await read_json("/v2/system/health")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in _UNAVAILABLE_STATUSES:
            raise
        return {"available": False, "reason": "system_health_unavailable"}
    except (httpx.RequestError, TimeoutError):
        return {"available": False, "reason": "system_health_unavailable"}

    summary = {"available": True, **snapshot}
    for section, rows in (
        ("workers", "unhealthy_workers"),
        ("model_instances", "unhealthy_instances"),
    ):
        if data := snapshot.get(section):
            summary[section] = {**data, rows: data[rows][:5]}
    return summary


_DISPLAY_ATTRIBUTE_ORDER = (
    "method",
    "path",
    "response_code",
    "response_flags",
    "duration",
    "upstream_cluster",
    "upstream_host",
    "request_id",
    "trace_id",
    "worker_id",
    "worker_name",
    "model_id",
    "model_instance_id",
    "role",
    "logger",
)


def _format_attributes(attributes: object) -> str:
    if not isinstance(attributes, dict) or not attributes:
        return ""
    ordered = [key for key in _DISPLAY_ATTRIBUTE_ORDER if key in attributes]
    ordered.extend(sorted(key for key in attributes if key not in ordered))
    pairs = []
    for key in ordered:
        value = " ".join(str(attributes[key]).split())
        if not value or value == "-":
            continue
        pairs.append(f"{key}={value}")
    return " ".join(pairs)


def _log_text(entries: list[dict]) -> str:
    # The endpoint orders newest first. The compactor keeps the end of its input.
    lines = []
    for entry in reversed(entries):
        parts = [
            entry[name]
            for name in ("timestamp", "service", "severity")
            if entry.get(name)
        ]
        if message := entry.get("message"):
            parts.append(message)
        if attrs := _format_attributes(entry.get("attributes")):
            parts.append(attrs)
        lines.append(" ".join(parts))
    return "\n".join(lines)


async def fetch_system_logs(
    *,
    read_json: ReadJSON,
    secrets: tuple[str, ...] = (),
    service: LogService = "all",
    severity: Optional[LogSeverity] = None,
    request_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    worker_id: Optional[int] = None,
    model_id: Optional[int] = None,
    model_instance_id: Optional[int] = None,
    keyword: Optional[str] = None,
    window: str = "15m",
    start: Optional[float] = None,
    end: Optional[float] = None,
    limit: int = 80,
    max_bytes: int = ON_DEMAND_LOG_MAX_BYTES,
) -> dict:
    """Read a bounded excerpt and redact the complete text before clipping."""
    params = {
        "service": service,
        "severity": severity,
        "request_id": request_id,
        "trace_id": trace_id,
        "worker_id": worker_id,
        "model_id": model_id,
        "model_instance_id": model_instance_id,
        "keyword": keyword,
        "window": window,
        "start": start,
        "end": end,
        "limit": limit,
    }
    unavailable = {"available": False, "reason": "log_query_unavailable", "entries": []}
    try:
        data = await read_json(
            "/v2/system/logs",
            params={key: value for key, value in params.items() if value is not None},
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in _UNAVAILABLE_STATUSES:
            raise
        data = unavailable
    except (httpx.RequestError, TimeoutError):
        data = unavailable

    if not data["available"]:
        return {**data, "next_action": _LOG_FALLBACK}

    raw = _log_text(data["entries"])
    excerpt = clean_log_text(
        redact_text(raw, secrets),
        max_bytes=min(max_bytes, ON_DEMAND_LOG_MAX_BYTES),
    )
    if excerpt["truncated"] or data.get("truncated"):
        excerpt.update(
            truncated=True,
            hint="Narrow the logs with a keyword, shorter window, or smaller limit.",
        )
    return {"available": True, "window": data.get("window"), **excerpt}
