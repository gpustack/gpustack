"""Platform-wide telemetry settings. Online exports never change startup Config."""

import asyncio
from functools import partial
import re
from typing import Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from gpustack.config.config import Config
from gpustack.observability.log_query import SystemLogQuery, query_system_logs
from gpustack.observability.otlp_export import send_batch, synthetic_batch
from gpustack.server.settings import SettingSpec
from gpustack.server.settings.reader import read_online_typed
from gpustack.utils.url_security import (
    async_check_host_addresses,
    validate_http_url,
    validate_resolved_addresses,
    extract_effective_ips,
)


def _check_literal(host: str) -> None:
    try:
        extract_effective_ips(host)
    except ValueError:
        return
    validate_resolved_addresses(host, [host], block_loopback=True)


def _http_target(url: str, authorization: Optional[str]):
    parsed = validate_http_url(url, allow_query=False, allow_fragment=False)
    if "\\" in url or "%" in parsed.netloc or parsed.netloc.endswith(":"):
        raise ValueError("Invalid telemetry URL")
    if authorization and parsed.scheme != "https":
        raise ValueError("Authorization requires HTTPS")
    _check_literal(parsed.hostname)
    return parsed


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    enabled: bool = False
    authorization: Optional[str] = Field(default=None, repr=False, max_length=8192)

    @model_validator(mode="after")
    def _validate_authorization(self):
        if self.authorization is not None and (
            not self.authorization
            or self.authorization != self.authorization.strip()
            or not self.authorization.isascii()
            or not self.authorization.isprintable()
        ):
            raise ValueError("Invalid Authorization header")
        return self


class _Export(_Settings):
    endpoint: str = Field(default="", max_length=2048)

    @model_validator(mode="after")
    def _validate_export(self):
        if (self.enabled or self.authorization) and not self.endpoint:
            raise ValueError("Collector endpoint is required")
        return self


class TraceExport(_Export):
    tls: bool = True

    @model_validator(mode="after")
    def _validate_target(self):
        if self.endpoint:
            if not re.fullmatch(
                r"(?:[A-Za-z0-9_.-]+|\[[0-9A-Fa-f:.]+\]):[0-9]{1,5}", self.endpoint
            ):
                raise ValueError("Expected OTLP/gRPC host:port")
            parsed = urlsplit("//" + self.endpoint)
            if not parsed.port:
                raise ValueError("Invalid OTLP/gRPC port")
            _check_literal(parsed.hostname)
        if self.authorization and not self.tls:
            raise ValueError("Authorization requires TLS")
        return self


class LogExport(_Export):
    @model_validator(mode="after")
    def _validate_target(self):
        if self.endpoint:
            parsed = _http_target(self.endpoint, self.authorization)
            if not parsed.path.strip("/"):
                raise ValueError("Expected full OTLP/HTTP logs URL")
        return self


class LogQuery(_Settings):
    url: str = Field(default="", max_length=2048)

    @model_validator(mode="after")
    def _validate_target(self):
        if (self.enabled or self.authorization) and not self.url:
            raise ValueError("Loki base URL is required")
        if self.url:
            _http_target(self.url, self.authorization)
            self.url = self.url.rstrip("/")
        return self


async def _prepare(*, session, cfg, current, candidate):
    url = candidate.get("url") or candidate.get("endpoint")
    if url and candidate.get("enabled"):
        host = urlsplit(url if "://" in url else "//" + url).hostname
        # Unavailable DNS must not prevent staging a deployment. Every sender
        # repeats the check and fails closed before dispatching a request.
        async with asyncio.timeout(5):
            await async_check_host_addresses(
                host, block_loopback=True, fail_closed_on_dns_error=False
            )
    return candidate


async def _test_export(key, *, session, cfg, current, candidate):
    if not candidate.get("endpoint"):
        return {"ok": False, "message": "Collector endpoint is required."}
    payload, correlation_id = synthetic_batch(key)
    try:
        await send_batch(key, candidate, payload)
    except Exception:
        return {"ok": False, "message": "Server OTLP test failed."}
    return {
        "ok": True,
        "message": f"Collector accepted Server test. Trace ID {correlation_id}.",
    }


def _query_snapshot(
    cfg: Config, url: Optional[str], authorization: Optional[str]
) -> Config:
    return cfg.model_copy(
        update={
            "log_query_url": url,
            "log_query_authorization": (
                SecretStr(authorization) if url and authorization else None
            ),
            "log_query_ca_file": None,
        }
    )


async def resolve_log_query(session, cfg: Config) -> Config:
    """Freeze one version per request. Never borrow deployment trust or credentials."""
    online = await read_online_typed(session, cfg, LOG_QUERY)
    if online is None:
        return cfg
    value = online.value
    return _query_snapshot(
        cfg, value.url if value.enabled else None, value.authorization
    )


async def _test_query(*, session, cfg, current, candidate):
    snapshot = _query_snapshot(cfg, candidate["url"], candidate.get("authorization"))
    result = await query_system_logs(
        snapshot, SystemLogQuery(limit=1, window="5m"), online=True
    )
    return {
        "ok": result.available,
        "message": (
            "Server Loki query succeeded."
            if result.available
            else "Server Loki query failed."
        ),
    }


def _trace_config(cfg: Config) -> dict:
    return {
        "enabled": bool(cfg.trace_otlp_endpoint and not cfg.disable_tracing),
        "endpoint": cfg.trace_otlp_endpoint or "",
        "tls": bool(cfg.trace_otlp_tls_dir),
    }


def _log_config(cfg: Config) -> dict:
    endpoint = cfg.log_otlp_endpoint or ""
    if endpoint:
        try:
            validate_http_url(endpoint, allow_query=False, allow_fragment=False)
        except ValueError:
            endpoint = ""
    return {
        "enabled": bool(endpoint),
        "endpoint": endpoint,
        "authorization": (
            cfg.log_otlp_authorization.get_secret_value()
            if cfg.log_otlp_authorization
            else None
        ),
    }


def _query_config(cfg: Config) -> dict:
    return {
        "enabled": bool(cfg.log_query_url),
        "url": cfg.log_query_url or "",
        "authorization": (
            cfg.log_query_authorization.get_secret_value()
            if cfg.log_query_authorization
            else None
        ),
    }


def _export_setup_hint(cfg: Config, key: str, values: dict) -> Optional[str]:
    from gpustack.observability.managed_export import is_forwarder_available

    if not values["enabled"]:
        return None
    if not getattr(cfg, f"managed_{key}"):
        return "setup_required"
    if not is_forwarder_available(cfg, key):
        return "forwarder_unavailable"
    return None


TRACE_EXPORT = SettingSpec(
    key="trace_export",
    schema=TraceExport,
    deployment_fields=("trace_otlp_endpoint", "trace_otlp_tls_dir"),
    from_config=_trace_config,
    secret_fields=("authorization",),
    binding_fields=("endpoint", "tls"),
    prepare=_prepare,
    test=partial(_test_export, "trace_export"),
    internal_default=Config.uses_chart_trace_receiver,
    setup_hint=_export_setup_hint,
)
LOG_EXPORT = SettingSpec(
    key="log_export",
    schema=LogExport,
    deployment_fields=(
        "log_otlp_endpoint",
        "log_otlp_authorization",
        "log_otlp_ca_file",
    ),
    from_config=_log_config,
    secret_fields=("authorization",),
    binding_fields=("endpoint",),
    prepare=_prepare,
    test=partial(_test_export, "log_export"),
    setup_hint=_export_setup_hint,
)
LOG_QUERY = SettingSpec(
    key="log_query",
    schema=LogQuery,
    deployment_fields=("log_query_url", "log_query_authorization", "log_query_ca_file"),
    from_config=_query_config,
    secret_fields=("authorization",),
    binding_fields=("url",),
    prepare=_prepare,
    test=_test_query,
)
