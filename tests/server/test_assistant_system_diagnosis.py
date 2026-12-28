from unittest.mock import AsyncMock

import httpx
import pytest

from gpustack.server.assistant_system_diagnosis import (
    fetch_system_health,
    fetch_system_logs,
)
from gpustack.server.assistant_tools import _SystemLogsQuery


def _http_error(status):
    request = httpx.Request("GET", "http://testserver/v2/system/health")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(
        "diagnostic endpoint failed", request=request, response=response
    )


@pytest.mark.asyncio
async def test_health_passes_counts_and_compacts_example_rows():
    rows = [{"id": index} for index in range(20)]
    data = {
        "database": {"ok": True, "latency_ms": 1.2},
        "workers": {"total": 39, "not_ready": 30, "unhealthy_workers": rows},
        "model_instances": {"total": 0, "unhealthy_instances": []},
    }
    read_json = AsyncMock(return_value=data)
    result = await fetch_system_health(read_json=read_json)
    read_json.assert_awaited_once_with("/v2/system/health")
    assert result["available"]
    assert result["database"] == data["database"]
    assert result["workers"]["not_ready"] == 30
    assert result["workers"]["unhealthy_workers"] == rows[:5]
    assert len(data["workers"]["unhealthy_workers"]) == 20


@pytest.mark.parametrize("status", [502, 503, 504])
@pytest.mark.asyncio
async def test_fetch_system_health_handles_upstream_unavailability(status):
    result = await fetch_system_health(
        read_json=AsyncMock(side_effect=_http_error(status))
    )
    assert result == {"available": False, "reason": "system_health_unavailable"}


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("endpoint", [fetch_system_health, fetch_system_logs])
@pytest.mark.asyncio
async def test_system_diagnostic_calls_propagate_access_denials(status, endpoint):
    read_json = AsyncMock(side_effect=_http_error(status))
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await endpoint(read_json=read_json)
    assert exc.value.response.status_code == status


@pytest.mark.asyncio
async def test_system_logs_redact_credentials_before_clipping():
    message = (
        "key gpustack_accessid_confidential\n"
        "Authorization: Bearer\nopaque-access-token\n"
        'password="multiline\nsecret-value"\n' + "x" * 290 + "PRIVATE\nMARKER"
    )
    data = {
        "available": True,
        "window": "15m",
        "entries": [
            {
                "timestamp": "2026-12-10T08:00:00Z",
                "service": "gpustack.server",
                "severity": "ERROR",
                "message": message,
            }
        ],
    }
    read_json = AsyncMock(return_value=data)
    result = await fetch_system_logs(
        read_json=read_json,
        secrets=("PRIVATE\nMARKER",),
        request_id="abc",
        service="gpustack.server",
        limit=20,
    )
    read_json.assert_awaited_once_with(
        "/v2/system/logs",
        params={
            "service": "gpustack.server",
            "window": "15m",
            "request_id": "abc",
            "limit": 20,
        },
    )
    assert result["available"]
    assert "gpustack.server ERROR" in result["text"]
    for secret in (
        "confidential",
        "opaque-access-token",
        "secret-value",
        "PRIVATE",
        "MARKER",
    ):
        assert secret not in result["text"]


@pytest.mark.asyncio
async def test_system_log_excerpt_has_six_kibibyte_utf8_cap_and_keeps_newest():
    data = {
        "available": True,
        "window": "24h",
        "entries": [{"message": f"{index}: " + "界" * 291} for index in range(80)],
    }
    result = await fetch_system_logs(
        read_json=AsyncMock(return_value=data), max_bytes=8192
    )
    assert result["truncated"]
    assert result["text"].splitlines()[-1].startswith("0: ")
    assert result["byte_length"] == len(result["text"].encode("utf-8")) <= 6144


@pytest.mark.parametrize(
    "reason", ["log_query_not_configured", "log_query_unavailable"]
)
@pytest.mark.asyncio
async def test_system_logs_preserve_unavailable_payload_and_offer_fallback(reason):
    payload = {
        "available": False,
        "reason": reason,
        "hint": "sample hint",
        "entries": [],
    }
    result = await fetch_system_logs(read_json=AsyncMock(return_value=payload))
    assert all(result[key] == value for key, value in payload.items())
    assert "inspect_system_health" in result["next_action"]
    assert "get_model_instance_logs" in result["next_action"]


@pytest.mark.asyncio
async def test_system_logs_format_structured_attributes_and_redact_values():
    data = {
        "available": True,
        "window": "15m",
        "entries": [
            {
                "timestamp": "2026-12-14T07:48:02Z",
                "service": "higress",
                "message": "Higress access log",
                "attributes": {
                    "request_id": "req-9",
                    "method": "GET",
                    "path": "/v2/models/5",
                    "response_code": "401",
                    "response_flags": "-",
                    "duration": "2",
                    "upstream_host": "127.0.0.1:30080",
                    "logger": "token=secret-attr",
                },
            }
        ],
    }
    result = await fetch_system_logs(
        read_json=AsyncMock(return_value=data), service="higress"
    )
    assert result["available"]
    line = result["text"]
    assert "Higress access log method=GET path=/v2/models/5 response_code=401" in line
    assert "duration=2 upstream_host=127.0.0.1:30080 request_id=req-9" in line
    assert "response_flags=" not in line
    assert "secret-attr" not in line


@pytest.mark.asyncio
async def test_system_logs_degrade_on_gateway_timeout():
    result = await fetch_system_logs(read_json=AsyncMock(side_effect=_http_error(504)))
    assert result["available"] is False
    assert result["reason"] == "log_query_unavailable"
    assert "inspect_request_trace" in result["next_action"]


@pytest.mark.asyncio
@pytest.mark.parametrize("truncated", [False, True])
async def test_system_log_compaction_suggests_supported_filters(truncated):
    read_json = AsyncMock(
        return_value={
            "available": True,
            "entries": [{"message": f"entry {i}"} for i in range(60)],
            "truncated": truncated,
        }
    )
    filters = _SystemLogsQuery(start=1.25, end=1.75)
    result = await fetch_system_logs(read_json=read_json, **filters.model_dump())
    params = read_json.await_args.kwargs["params"]
    assert (params["start"], params["end"]) == (1.25, 1.75)
    assert result["truncated"] and result["kept_lines"] == 30
    assert "tail" not in result["hint"]
    for field in ("keyword", "window", "limit"):
        assert field in result["hint"]
