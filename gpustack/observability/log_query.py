"""Read a bounded interval from Loki's native OTLP log store."""

import asyncio
import json
import logging
import ssl
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, List, Literal, Optional, get_args
from urllib.parse import urlsplit

import aiohttp
from pydantic import BaseModel, ConfigDict, Field

from gpustack.config.config import Config
from gpustack.monitoring.prometheus import parse_window
from gpustack.utils.redaction import redact_text
from gpustack.utils.url_security import (
    async_check_host_addresses,
    validate_resolved_addresses,
)

logger = logging.getLogger(__name__)

LogService = Literal[
    "all", "gpustack.server", "gpustack.worker", "higress", "gpustack.engine"
]
LogSeverity = Literal["ERROR", "WARNING", "INFO"]
_SERVICES = frozenset(get_args(LogService)) - {"all"}
_SEVERITIES = {
    "ERROR": "ERROR|CRITICAL|FATAL",
    "WARNING": "WARNING|WARN|ERROR|CRITICAL|FATAL",
    "INFO": "INFO|WARNING|WARN|ERROR|CRITICAL|FATAL",
}
_FILTER_FIELDS = (
    "request_id",
    "trace_id",
    "worker_id",
    "model_id",
    "model_instance_id",
)
_ATTRIBUTE_FIELDS = (
    *_FILTER_FIELDS,
    "logger",
    "method",
    "path",
    "response_code",
    "response_flags",
    "duration",
    "upstream_cluster",
    "upstream_host",
    "role",
    "worker_name",
)
_QUERY_TIMEOUT = 5
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_WINDOW_SECONDS = 24 * 60 * 60
_NS_PER_SECOND = 10**9


def redact_diagnostic_text(value: str) -> str:
    """Mask recognizable credentials in free-form diagnostic text."""
    return redact_text(value, keep_keys=False)


class SystemLogQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: LogService = "all"
    severity: Optional[LogSeverity] = None
    request_id: Optional[str] = Field(default=None, max_length=128)
    trace_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-fA-F]{1,32}$")
    worker_id: Optional[int] = Field(default=None, gt=0)
    model_id: Optional[int] = Field(default=None, gt=0)
    model_instance_id: Optional[int] = Field(default=None, gt=0)
    keyword: Optional[str] = Field(default=None, max_length=120)
    window: str = Field(default="15m", max_length=16)
    start: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    end: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    limit: int = 100

    def time_range(self) -> tuple[int, int]:
        """Return Loki's nanosecond bounds for a relative or explicit interval."""
        if self.start is None and self.end is None:
            try:
                seconds = parse_window(self.window)
            except ValueError:
                raise ValueError("Invalid log query window") from None
            if seconds > _MAX_WINDOW_SECONDS:
                raise ValueError("Log query window cannot exceed 24 hours")
            end = time.time_ns()
            return end - seconds * _NS_PER_SECOND, end

        if self.start is None or self.end is None:
            raise ValueError("Both start and end are required")
        start, end = (
            round(Decimal(str(value)) * _NS_PER_SECOND)
            for value in (self.start, self.end)
        )
        if end >= 2**63:
            raise ValueError("Log query timestamp is out of range")
        if not 0 < end - start <= _MAX_WINDOW_SECONDS * _NS_PER_SECOND:
            raise ValueError("Log query range must be positive and at most 24 hours")
        return start, end


class SystemLogEntry(BaseModel):
    timestamp_ns: int
    timestamp: datetime
    service: str
    severity: Optional[str] = None
    message: str
    attributes: Dict[str, str]


class SystemLogResponse(BaseModel):
    available: bool
    reason: Optional[str] = None
    hint: Optional[str] = None
    entries: List[SystemLogEntry] = Field(default_factory=list)
    truncated: bool = False
    window: Optional[str] = None


def build_logql(filters: SystemLogQuery) -> str:
    """Build LogQL from validated filters with Go-compatible string literals."""
    if filters.service == "all":
        selector = '{service_name=~"higress|gpustack[.](server|worker|engine)"}'
    else:
        selector = f'{{service_name="{filters.service}"}}'

    stages = [selector]
    if filters.keyword:
        stages.append(f"|= {json.dumps(filters.keyword, ensure_ascii=False)}")
    if filters.severity:
        stages.append(f'| severity_text=~"(?i){_SEVERITIES[filters.severity]}"')
    for name in _FILTER_FIELDS:
        value = getattr(filters, name)
        if value is not None:
            if name == "trace_id":
                value = value.lower()
            stages.append(f"| {name}={json.dumps(str(value), ensure_ascii=False)}")
    return " ".join(stages)


def _parse_entries(payload: dict) -> List[SystemLogEntry]:
    data = payload["data"]
    if payload["status"] != "success" or data["resultType"] != "streams":
        raise ValueError("Expected Loki log streams")

    entries = []
    for stream in data["result"]:
        labels = stream["stream"]
        service = labels.get("service_name") if isinstance(labels, dict) else None
        if service not in _SERVICES:
            continue
        for timestamp, message, *metadata in stream["values"]:
            # Loki can group lines by metadata labels or return metadata per line.
            fields = {**labels, **metadata[0]} if metadata else labels
            timestamp_ns = int(timestamp)
            seconds, nanos = divmod(timestamp_ns, _NS_PER_SECOND)
            entries.append(
                SystemLogEntry(
                    timestamp_ns=timestamp_ns,
                    timestamp=datetime.fromtimestamp(seconds, timezone.utc).replace(
                        microsecond=nanos // 1000
                    ),
                    service=service,
                    severity=fields.get("severity_text") or fields.get("severity"),
                    message=redact_diagnostic_text(message),
                    attributes={
                        name: redact_diagnostic_text(str(fields[name]))
                        for name in _ATTRIBUTE_FIELDS
                        if name in fields
                    },
                )
            )
    return sorted(entries, key=lambda entry: entry.timestamp_ns, reverse=True)


class _OnlineResolver(aiohttp.resolver.ThreadedResolver):
    """Recheck the addresses aiohttp actually connects to after preflight."""

    async def resolve(self, host, port=0, family=0):
        addresses = await super().resolve(host, port, family)
        validate_resolved_addresses(
            host, (item["host"] for item in addresses), block_loopback=True
        )
        return addresses


async def _read_loki_response(
    url: str,
    params: dict,
    authorization: Optional[str],
    ca_file: Optional[str],
    *,
    online: bool = False,
) -> List[SystemLogEntry]:
    headers = {"Accept": "application/json"}
    if authorization:
        headers["Authorization"] = authorization
    tls = ssl.create_default_context(cafile=ca_file) if ca_file else True
    timeout = aiohttp.ClientTimeout(total=_QUERY_TIMEOUT, ceil_threshold=float("inf"))
    connector = aiohttp.TCPConnector(resolver=_OnlineResolver()) if online else None
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async with session.get(
            url, params=params, headers=headers, ssl=tls, allow_redirects=False
        ) as response:
            if response.status != 200:
                raise ValueError("Loki query returned an error")
            body = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                    raise ValueError("Loki query response exceeded its size limit")
                body.extend(chunk)
    return _parse_entries(json.loads(body))


async def query_system_logs(
    cfg: Config, filters: SystemLogQuery, *, online: bool = False
) -> SystemLogResponse:
    """Query Loki or report an unavailable source without upstream details."""
    start, end = filters.time_range()
    url = cfg.get_log_query_url()
    if not url:
        return SystemLogResponse(
            available=False,
            reason="log_query_not_configured",
            hint=(
                "Configure Loki Query in Settings or set GPUSTACK_LOG_QUERY_URL "
                "to query exported system logs."
            ),
        )

    limit = max(1, min(filters.limit, 100))
    params = {
        "query": build_logql(filters),
        "start": str(start),
        "end": str(end),
        "limit": limit,
        "direction": "backward",
    }
    authorization = cfg.log_query_authorization
    try:
        async with asyncio.timeout(_QUERY_TIMEOUT):
            if online:
                await async_check_host_addresses(
                    urlsplit(url).hostname, block_loopback=True
                )
            entries = await _read_loki_response(
                f"{url}/loki/api/v1/query_range",
                params,
                authorization.get_secret_value() if authorization else None,
                cfg.log_query_ca_file,
                online=online,
            )
    except (
        aiohttp.ClientError,
        OSError,
        OverflowError,
        RecursionError,
        ValueError,
        TypeError,
        KeyError,
    ) as exc:
        logger.warning("Loki query failed (%s)", type(exc).__name__)
        return SystemLogResponse(
            available=False,
            reason="log_query_unavailable",
            hint="Check the configured Loki query endpoint or narrow the query.",
        )
    return SystemLogResponse(
        available=True,
        entries=entries[:limit],
        # Loki does not report if additional matches exist beyond its limit.
        truncated=len(entries) >= limit,
        window=filters.window if filters.start is None else None,
    )
