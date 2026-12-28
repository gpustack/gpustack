import asyncio
import json
from functools import partial
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gpustack.server.assistant_deployment import _gpu_summary
from gpustack.server.assistant_diagnosis import (
    AUTO_LOG_MAX_BYTES,
    LOG_FETCH_TIMEOUT_SECONDS,
    MAX_LOG_LINE_CHARS,
    ON_DEMAND_LOG_MAX_BYTES,
    _RAW_LOG_MAX_BYTES,
    clean_log_text,
    detect_log_patterns,
    fetch_model_instance_logs,
    inspect_model_diagnostics,
    inspect_model_instance,
    summarize_page_instance,
)
from gpustack.server.assistant_stream import (
    StreamingASGITransport,
    _tool_error,
)
from gpustack.server.assistant_tools import _worker_summary
from gpustack.utils.redaction import redact_text

_LOGS_PATH = "/v2/model-instances/7/logs"
_OPTIONS_PATH = "/v2/model-instances/7/log-options"


def test_redact_text_skips_empty_secrets():
    text = "Request failed (retry later)."
    assert redact_text(text, ("", "unrelated-secret")) == text


def _log_options_response(*, previous_worker=3, source=None):
    previous = {"previous": True, "containers": ["default"]}
    if source is not None:
        previous["sources"] = [
            {
                "id": source,
                "label": "Engine",
                "worker_id": previous_worker,
                "previous": True,
                "restart_count": 1,
                "kind": "workload",
                "container_name": "default",
                "available": True,
            }
        ]
    workers = [{"worker_id": 3, "restarts": [{"containers": ["default"]}]}]
    if previous_worker == 3:
        workers[0]["restarts"].append(previous)
    else:
        workers.append({"worker_id": previous_worker, "restarts": [previous]})
    return httpx.Response(200, json={"main_worker_id": 3, "workers": workers})


def test_clean_log_formats_and_collapses_updates():
    long_line = "x" * (MAX_LOG_LINE_CHARS + 20)
    raw = (
        "\x1b[32mbooting\x1b[0m\r\n"
        "Loading safetensors checkpoint shards: 0%|  |\r"
        "Loading safetensors checkpoint shards: 50%|█ |\r"
        "Loading safetensors checkpoint shards: 75%|█ |\r"
        "Loading safetensors checkpoint shards: 100%|██|\n"
        "ready\n"
        "Downloading file: 0% [    ]\r"
        "Downloading file: 25% [=   ]\r"
        "Downloading file: 100% [====]\n"
        "heartbeat\nheartbeat\nheartbeat\n"
        f"{long_line}\n"
    )

    result = clean_log_text(raw, max_bytes=AUTO_LOG_MAX_BYTES)

    assert result["text"].splitlines() == [
        "booting",
        "Loading safetensors checkpoint shards: 0%|  |",
        "[... 2 progress lines omitted]",
        "Loading safetensors checkpoint shards: 100%|██|",
        "ready",
        "Downloading file: 0% [    ]",
        "[... 1 progress lines omitted]",
        "Downloading file: 100% [====]",
        "heartbeat [repeated 3 times]",
        long_line[: MAX_LOG_LINE_CHARS - 3] + "...",
    ]
    assert result["total_lines"] == 13
    assert result["kept_lines"] == 10
    assert result["truncated"]
    assert result["hint"]


@pytest.mark.parametrize("max_bytes", [AUTO_LOG_MAX_BYTES, ON_DEMAND_LOG_MAX_BYTES])
def test_clean_log_budgets_utf8_lines(max_bytes):
    lines = [f"{i:02d} " + "模型" * 50 for i in range(40)]

    result = clean_log_text("\n".join(lines), max_bytes=max_bytes)

    encoded = result["text"].encode("utf-8")
    assert result["byte_length"] == len(encoded) <= max_bytes
    kept = result["kept_lines"]
    assert kept == (max_bytes + 1) // 304
    assert result["text"].splitlines() == lines[-kept:]
    assert result["truncated"]


def test_clean_log_reserves_space_for_errors_before_a_large_tail():
    lines = ["ERROR: failed to start", *(f"normal line {i}" for i in range(50))]
    result = clean_log_text("\n".join(lines), max_bytes=64)
    assert result["text"].splitlines()[0] == lines[0]
    assert result["text"].splitlines()[-1] == lines[-1]
    assert result["byte_length"] == len(result["text"].encode()) <= 64


def test_clean_log_keyword_keeps_unique_context_and_newest_matches():
    lines = [
        "unrelated",
        "before",
        "Found NEEDLE",
        "needle again",
        "after",
        "unrelated",
        "second context",
        "Latest Needle",
        "last context",
        "unrelated",
    ]
    raw = "\n".join(lines)
    result = clean_log_text(raw, max_bytes=4096, keyword="needle")
    assert result["text"].splitlines() == lines[1:5] + lines[6:9]
    assert result["truncated"]

    result = clean_log_text(raw, max_bytes=44, keyword="needle")
    assert result["text"].splitlines() == lines[6:9]
    assert result["kept_lines"] == 3


@pytest.mark.parametrize("max_bytes", [12, 24, 49])
def test_clean_log_preserves_tail_and_merges_earlier_errors(max_bytes):
    lines = [
        "FATAL discarded",
        "FAILED load",
        "normal line",
        "Exception",
        "OOM",
        "more context",
        "OOM",
        "runtimeError",
        "ready",
    ]
    result = clean_log_text(
        "\n".join(lines), max_bytes=max_bytes, tail_lines=2, error_lines=2
    )

    expected = {12: ["ready"], 24: lines[-3:], 49: [lines[3], *lines[-3:]]}
    assert result["text"].splitlines() == expected[max_bytes]
    assert result["byte_length"] <= max_bytes
    assert result["truncated"]


@pytest.mark.asyncio
async def test_fetch_logs_redacts_full_lines_and_discovers_current_containers():
    long_secret = "s" * 500
    log_lines = [f"entry {i} " + "x" * 100 for i in range(8)]
    raw = "\n".join([*log_lines, f'password="{long_secret}"', "token=abc123", "ready"])
    record_source = Mock()

    def handler(request):
        if request.url.path == _OPTIONS_PATH:
            return httpx.Response(
                200,
                json={
                    "main_worker_id": 3,
                    "workers": [
                        {
                            "worker_id": 4,
                            "restarts": [{"containers": ["subordinate"]}],
                        },
                        {
                            "worker_id": 3,
                            "restarts": [
                                {"containers": ["default", "ray-head"]},
                                {"previous": True, "containers": ["previous"]},
                            ],
                        },
                    ],
                },
            )
        assert request.url.path == _LOGS_PATH
        assert dict(request.url.params) == {
            "tail": "50",
            "follow": "false",
            "container_name": "ray-head",
        }
        return httpx.Response(200, text=raw)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(
            api,
            7,
            tail=50,
            container="ray-head",
            redact=redact_text,
            record_source=record_source,
        )

    assert result["available"]
    assert result["containers"] == ["default", "ray-head"]
    assert result["text"].splitlines() == [
        *log_lines,
        "password=••••••",
        "token=••••••",
        "ready",
    ]
    assert result["byte_length"] == len(result["text"].encode("utf-8")) > 400
    record_source.assert_called_once_with("/model-instances/7/logs", "11 log lines")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_round,current_status,previous_worker,source,previous_status",
    [
        ("auto", 200, 3, None, 200),
        ("auto", 404, 3, None, 200),
        ("auto", 200, 3, None, 404),
        ("auto", 200, 4, "worker-four-archive", 200),
        ("current", 200, 3, None, 200),
        ("previous", 200, 3, None, 200),
    ],
)
async def test_fetch_log_rounds(
    log_round, current_status, previous_worker, source, previous_status
):
    calls = []
    record_source = Mock()

    def handler(request):
        if request.url.path == _OPTIONS_PATH:
            return _log_options_response(previous_worker=previous_worker, source=source)
        if request.url.path == "/v2/model-instances/7":
            assert current_status == 404
            return httpx.Response(200, json={"id": 7, "restart_count": 2})
        assert request.url.path == _LOGS_PATH
        params = dict(request.url.params)
        calls.append(params)
        if "worker_id" in params:
            return httpx.Response(
                previous_status, text="CUDA out of memory api_key=archived-secret"
            )
        return httpx.Response(current_status, text="Starting new Engine")

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(
            api, 7, log_round=log_round, redact=redact_text, record_source=record_source
        )

    if log_round != "previous":
        assert calls[0] == {"tail": "200", "follow": "false"}
        assert result["log_round"] == "current"
        assert result["available"] is (current_status == 200)
        assert "detected_patterns" not in result
        if result["available"]:
            assert result["text"] == "Starting new Engine"
    if log_round == "current":
        assert len(calls) == 1
        assert "previous_logs" not in result
        return

    expected_selector = {"source": source} if source else {"previous": "true"}
    assert calls[-1] == {
        "tail": "200",
        "follow": "false",
        "worker_id": str(previous_worker),
        **expected_selector,
    }
    previous = result if log_round == "previous" else result["previous_logs"]
    assert previous["log_round"] == "previous"
    assert previous["worker_id"] == previous_worker
    assert previous.get("restart_count") == (1 if source else None)
    assert previous["available"] is (previous_status == 200)
    if previous["available"]:
        assert previous["text"] == "CUDA out of memory api_key=••••••"
        assert previous["detected_patterns"][0]["code"] == "cuda_oom"
        path, summary = record_source.call_args.args
        assert path.startswith("/model-instances/7/logs?")
        assert dict(httpx.URL(path).params) == {
            "worker_id": str(previous_worker),
            **expected_selector,
        }
        assert summary == "1 previous-round log lines"
    assert "archived-secret" not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404, 503])
async def test_fetch_log_http_status(status):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": status})
        await send({"type": "http.response.body", "body": b"private upstream error"})

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=StreamingASGITransport(app=app)
    ) as api:
        if status == 503:
            result = await fetch_model_instance_logs(api, 7, redact=redact_text)
            assert result == {
                "instance_id": 7,
                "available": False,
                "error": "Log fetch returned HTTP 503.",
            }
        else:
            with pytest.raises(httpx.HTTPStatusError) as error:
                await fetch_model_instance_logs(api, 7, redact=redact_text)
            assert error.value.response.status_code == status
            assert _tool_error(error.value) == {
                "error": f"GPUStack API returned HTTP {status}."
            }


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_path", [_LOGS_PATH, _OPTIONS_PATH, "previous"])
async def test_fetch_logs_deadline_with_streaming_asgi(blocked_path):
    closed = asyncio.Event()
    requested = []

    async def app(scope, receive, send):
        path = scope["path"]
        if b"previous=true" in scope["query_string"]:
            path = "previous"
        requested.append(path)
        try:
            await send({"type": "http.response.start", "status": 200})
            if path == blocked_path:
                await asyncio.Future()
            body = (
                _log_options_response().content if path == _OPTIONS_PATH else b"ready"
            )
            await send({"type": "http.response.body", "body": body})
        finally:
            if path == blocked_path:
                closed.set()

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=StreamingASGITransport(app=app)
    ) as api:
        result = await fetch_model_instance_logs(
            api, 7, timeout=0.05, redact=redact_text
        )

    assert closed.is_set()
    if blocked_path == _LOGS_PATH:
        assert result["available"] is False
        assert result["error"] == "Log fetch timed out."
        assert result["hint"]
        assert result["previous_logs"]["error"] == "Log fetch timed out."
        assert "previous" not in requested
    else:
        assert result["available"]
        assert result["text"] == "ready"
        if blocked_path == "previous":
            assert result["previous_logs"]["error"] == "Log fetch timed out."
        else:
            assert result["containers"] == []


@pytest.mark.asyncio
async def test_auto_reads_current_stream_while_archive_discovery_is_blocked():
    consumed = asyncio.Event()

    class CurrentStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            consumed.set()
            yield b"current"

    async def handler(request):
        if request.url.path == _OPTIONS_PATH:
            await consumed.wait()
            return _log_options_response()
        if request.url.params.get("previous"):
            return httpx.Response(200, text="previous")
        return httpx.Response(200, stream=CurrentStream())

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(
            api, 7, timeout=0.5, redact=redact_text
        )
    assert result["text"] == "current"
    assert result["previous_logs"]["text"] == "previous"


@pytest.mark.asyncio
async def test_auto_cancels_pending_discovery_with_current_stream():
    discovering = asyncio.Event()
    closed = asyncio.Event()

    class CurrentStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.Future()
            yield b"unreachable"

    async def handler(request):
        if request.url.path == _OPTIONS_PATH:
            discovering.set()
            try:
                await asyncio.Future()
            finally:
                closed.set()
        return httpx.Response(200, stream=CurrentStream())

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        task = asyncio.create_task(
            fetch_model_instance_logs(api, 7, redact=redact_text)
        )
        await asyncio.wait_for(discovering.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [False, True])
async def test_fetch_logs_caps_stream_and_closes_response(history):
    class ServingLogs(httpx.AsyncByteStream):
        chunks_read = 0
        closed = False

        async def __aiter__(self):
            for index in range(64):
                self.chunks_read += 1
                yield f"line {index:02d}\n".encode() * 1000

        async def aclose(self):
            self.closed = True

    current_stream = ServingLogs()
    previous_stream = ServingLogs()

    def handler(request):
        if request.url.path == _LOGS_PATH:
            stream = (
                previous_stream
                if request.url.params.get("previous")
                else current_stream
            )
            return httpx.Response(200, stream=stream)
        if history:
            return _log_options_response()
        return httpx.Response(502)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(
            api, 7, redact=redact_text, max_bytes=150
        )

    streams = [current_stream, previous_stream] if history else [current_stream]
    excerpts = [result, result["previous_logs"]] if history else [result]
    assert all(stream.closed for stream in streams)
    assert sum(stream.chunks_read for stream in streams) <= 34
    assert all(excerpt["available"] and excerpt["truncated"] for excerpt in excerpts)
    assert sum(excerpt["total_lines"] for excerpt in excerpts) == (
        _RAW_LOG_MAX_BYTES // len(b"line 00\n")
    )
    assert sum(excerpt["byte_length"] for excerpt in excerpts) <= 150


@pytest.mark.asyncio
async def test_fetch_logs_omits_oversized_line_before_redaction():
    oversized = "x" * 100_000

    def handler(request):
        if request.url.path == _LOGS_PATH:
            return httpx.Response(200, text=f"before\n{oversized}\nafter")
        return httpx.Response(502)

    def redact(text):
        assert oversized not in text
        return redact_text(text)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(api, 7, redact=redact)

    assert result["text"] == "before\n[... oversized log line omitted]\nafter"
    assert result["truncated"]


async def _read(api, path, *, params=None):
    response = await api.get(f"/v2{path}", params=params)
    response.raise_for_status()
    return response.json()


def _gpu(worker_id, index, name, capability, used_gib):
    return {
        "worker_id": worker_id,
        "index": index,
        "name": name,
        "compute_capability": capability,
        "memory": {"total": 40 << 30, "used": used_gib << 30, "allocated": 0},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("log_status", [200, "timeout", 404])
async def test_inspection_aggregates_resources_and_survives_unavailable_logs(
    log_status,
):
    instance = {
        "id": 7,
        "name": "target",
        "model_id": 1,
        "model_name": "demo",
        "role": "decode",
        "state": "error",
        "state_message": "startup rejected role-value",
        "worker_id": 3,
        "worker_name": "target-worker",
        "worker_ip": "192.0.2.1",
        "cluster_id": None,
        "gpu_indexes": [1],
        "restart_count": 0,
        "download_progress": 100,
    }
    sibling = {
        **instance,
        "id": 8,
        "name": "healthy",
        "state": "running",
        "worker_id": 4,
        "worker_name": "sibling-worker",
        "gpu_indexes": [2],
    }

    def handler(request):
        assert request.headers["x-organization-id"] == "10"
        path = request.url.path
        params = request.url.params
        if path == "/v2/model-instances/7":
            return httpx.Response(200, json=instance)
        if path == "/v2/models/1":
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "name": "demo",
                    "cluster_id": 1,
                    "backend": "vllm",
                    "backend_version": "0.1",
                    "backend_parameters": ["--default-flag"],
                    "env": {
                        "SHARED": "shared-value",
                        "CUDA_VISIBLE_DEVICES": "0",
                        "VLLM_ATTENTION_BACKEND": "INVALID",
                        "HF_TOKEN": "private-hf",
                        "API_KEY": "private-api",
                        "CUSTOM_VAR": "private-custom",
                    },
                    "roles": [
                        {"name": "prefill", "backend_parameters": ["--prefill"]},
                        {
                            "name": "decode",
                            "backend": "sglang",
                            "backend_version": "2.0",
                            "env_mode": "merge",
                            "env": {
                                "ROLE_ONLY": "role-value",
                                "CUDA_VISIBLE_DEVICES": "99",
                                "VLLM_API_KEY": "private-vllm",
                                "SECRET_KEY": "private-secret",
                            },
                            "backend_parameters": [
                                "--decode",
                                "--token",
                                "token-value",
                                "--label=shared-value",
                            ],
                        },
                    ],
                    "disaggregation": {"mode": "custom"},
                    "role_status": {"decode": {"ready": 1}},
                    "state_message": "deployment read shared-value",
                },
            )
        if path == "/v2/workers/3":
            return httpx.Response(
                200, json={"id": 3, "name": "target-worker", "status": {}}
            )
        if path == "/v2/gpu-devices":
            # The API filters by cluster and can return other workers' GPUs.
            assert params["worker_id"] in ("3", "4")
            assert params["cluster_id"] == "1"
            assert params["page"] in ("1", "2")
            return httpx.Response(
                200,
                json={
                    "items": (
                        [_gpu(4, 2, "H100", "9.0", 5)]
                        if params["page"] == "1"
                        else [_gpu(3, 1, "A100", "8.0", 32)]
                    ),
                    "pagination": {"totalPage": 2},
                },
            )
        if path == "/v2/model-instances":
            assert dict(params) == {"model_id": "1", "page": "0"}
            return httpx.Response(
                200,
                json={
                    "items": [
                        instance,
                        {**sibling, "id": 9, "role": "prefill"},
                        sibling,
                    ]
                },
            )
        if path == _LOGS_PATH:
            assert dict(params) == {"tail": "200", "follow": "false"}
            assert request.extensions["timeout"]["read"] == LOG_FETCH_TIMEOUT_SECONDS
            if log_status == "timeout":
                raise httpx.ReadTimeout("slow worker", request=request)
            return httpx.Response(
                log_status,
                text="\n".join(f"{i} " + "错" * 100 for i in range(30))
                + "\nlaunch rejected role-value",
            )
        assert path == _OPTIONS_PATH
        return httpx.Response(502)

    async with httpx.AsyncClient(
        base_url="http://assistant.test",
        transport=httpx.MockTransport(handler),
        headers={"x-organization-id": "10"},
    ) as api:
        result = await inspect_model_instance(
            api,
            7,
            read_json=_read,
            gpu_summary=_gpu_summary,
            worker_summary=_worker_summary,
        )

    expected_instance = {
        key: value for key, value in instance.items() if key != "cluster_id"
    }
    expected_instance["state_message"] = "startup rejected ••••••"
    assert result["instance"] == expected_instance
    assert result["model"]["state_message"] == "deployment read ••••••"
    assert result["model"]["backend"] == "sglang"
    assert result["model"]["backend_version"] == "2.0"
    assert result["model"]["env"] == {
        "CUDA_VISIBLE_DEVICES": "99",
        "VLLM_ATTENTION_BACKEND": "INVALID",
        "SHARED": "••••••",
        "ROLE_ONLY": "••••••",
        "HF_TOKEN": "••••••",
        "VLLM_API_KEY": "••••••",
        "API_KEY": "••••••",
        "SECRET_KEY": "••••••",
        "CUSTOM_VAR": "••••••",
    }
    assert result["model"]["role_status"] == {"decode": {"ready": 1}}
    assert result["model"]["backend_parameters"] == [
        "--decode",
        "--token",
        "••••••",
        "--label=••••••",
    ]
    assert result["worker"] == {"id": 3, "name": "target-worker"}
    assert [gpu["worker_id"] for gpu in result["gpus"]] == [3]
    assert result["healthy_sibling_diff"] == {
        "target": {
            "instance_id": 7,
            "worker_id": 3,
            "worker_name": "target-worker",
            "gpu_indexes": [1],
            "gpus": [
                {"index": 1, "name": "A100", "compute_capability": "8.0", "free_gib": 8}
            ],
        },
        "sibling": {
            "instance_id": 8,
            "worker_id": 4,
            "worker_name": "sibling-worker",
            "gpu_indexes": [2],
            "gpus": [
                {
                    "index": 2,
                    "name": "H100",
                    "compute_capability": "9.0",
                    "free_gib": 35,
                }
            ],
        },
    }
    serialized = json.dumps(result)
    assert all(
        secret not in serialized
        for secret in ("shared-value", "role-value", "token-value")
    )
    if log_status == 200:
        assert result["logs"]["available"]
        assert result["logs"]["truncated"]
        assert result["logs"]["text"].endswith("launch rejected ••••••")
        assert result["logs"]["byte_length"] <= AUTO_LOG_MAX_BYTES
    else:
        assert not result["logs"]["available"]
        assert result["logs"]["error"] == (
            "Log fetch timed out."
            if log_status == "timeout"
            else "Instance logs are unavailable (HTTP 404)."
        )


@pytest.mark.asyncio
async def test_inspect_pending_unassigned_instance_survives_optional_reads():
    def handler(request):
        if request.url.path == "/v2/model-instances/7":
            return httpx.Response(
                200,
                json={"id": 7, "model_id": 1, "name": "pending", "state": "pending"},
            )
        assert request.url.path in ("/v2/models/1", "/v2/model-instances")
        return httpx.Response(403)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await inspect_model_instance(
            api,
            7,
            read_json=_read,
            gpu_summary=_gpu_summary,
            worker_summary=_worker_summary,
        )

    assert result == {
        "instance": {"id": 7, "model_id": 1, "name": "pending", "state": "pending"},
        "logs": {
            "instance_id": 7,
            "available": False,
            "error": "Model instance is not assigned to a worker.",
        },
    }


def test_summarize_page_instance_projects_redacts_and_clips_message():
    row = {
        "id": 7,
        "name": "target",
        "model_id": 1,
        "role": "prefill",
        "worker_id": None,
        "state": "error",
        "state_message": "password=secret-value " + "错" * 800,
        "gpu_indexes": [],
        "restart_count": 0,
        "created_at": "2026-12-07T00:00:00Z",
        "env": {"API_KEY": "env-value"},
    }
    result = summarize_page_instance(row)

    assert result == {
        "id": 7,
        "name": "target",
        "model_id": 1,
        "role": "prefill",
        "state": "error",
        "state_message": ("password=•••••• " + "错" * 800)[:500],
        "gpu_indexes": [],
        "restart_count": 0,
    }


@pytest.mark.parametrize(
    "code, text",
    [
        ("cuda_oom", "torch.OutOfMemoryError: CUDA out of memory"),
        ("cuda_oom", "CUDA error: out of memory"),
        ("cuda_oom", "RuntimeError: CUBLAS_STATUS_ALLOC_FAILED"),
        ("cuda_oom", "NPU HBM OOM while allocating a tensor"),
        ("kv_cache_insufficient", "No available memory for the cache blocks"),
        ("kv_cache_insufficient", "Insufficient KV cache memory"),
        ("kv_cache_insufficient", "max_model_len is larger than KV cache capacity"),
        ("kv_cache_insufficient", "Try increasing gpu_memory_utilization"),
        ("kv_cache_insufficient", "Reduce --max-model-len to fit the cache"),
        (
            "kv_cache_insufficient",
            "The model's max seq len (131072) is larger than the maximum number "
            "of tokens that can be stored in KV cache (40960).",
        ),
        ("oom_killed", "Container terminated: OOMKilled"),
        ("oom_killed", "Engine exited with code 137"),
        ("oom_killed", "Worker exit code: 137"),
        ("oom_killed", "Process terminated with signal SIGKILL"),
        ("oom_killed", "Out of memory: Killed process 123 (python)"),
        ("nccl_error", "NCCL error: unhandled system error"),
        ("nccl_error", "watchdog caught collective operation timeout"),
        ("nccl_error", "HCCL error during initialization"),
        ("model_download_auth_or_network", "403 Forbidden: gated repo"),
        ("model_download_auth_or_network", "Gated repository download returned 401"),
        ("model_download_auth_or_network", "HuggingFace download timeout"),
        ("model_download_auth_or_network", "ModelScope ConnectionError"),
        ("model_download_auth_or_network", "Connection error fetching huggingface.co"),
        ("port_conflict", "OSError: Address already in use"),
        ("port_conflict", "listen EADDRINUSE: 0.0.0.0:8000"),
        ("quantization_or_arch_mismatch", "compute capability 7.0 is unsupported"),
        ("quantization_or_arch_mismatch", "FP8 requires GPU compute capability 8.9"),
        ("quantization_or_arch_mismatch", "AWQ is incompatible with GPU arch"),
        ("quantization_or_arch_mismatch", "GPTQ is not supported on this GPU"),
        ("quantization_or_arch_mismatch", "Marlin unsupported for this GPU arch"),
        ("checkpoint_corrupt_or_missing", "safetensors_rust.SafetensorError: corrupt"),
        ("checkpoint_corrupt_or_missing", "invalid header in checkpoint"),
        ("checkpoint_corrupt_or_missing", "Missing weight files in snapshot"),
        (
            "checkpoint_corrupt_or_missing",
            "FileNotFoundError: /models/qwen/config.json",
        ),
    ],
)
def test_detect_log_failure_fingerprints(code, text):
    patterns = detect_log_patterns(text)
    assert [pattern["code"] for pattern in patterns] == [code]
    assert patterns[0]["likely_cause"]
    assert patterns[0]["evidence"] == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Server ready on port 8000",
        "Loading safetensors checkpoint shards: 100%",
        "max_model_len=8192 gpu_memory_utilization=0.9",
        "Available KV cache memory: 12 GiB",
        "Using NCCL and AWQ on compute capability 8.0",
        "GET /v2/models 401 Unauthorized",
        "FileNotFoundError: /tmp/unrelated.log",
    ],
)
def test_detect_log_patterns_ignores_normal_output(text):
    assert detect_log_patterns(text) == []


def test_detect_log_patterns_deduplicates_clips_and_caps():
    text = "\n".join(
        [
            "CUDA out of memory " + "x" * 500,
            "CUDA out of memory again",
            "No available memory for the cache blocks",
            "OOMKilled",
            "NCCL error",
            "Address already in use",
        ]
    )
    patterns = detect_log_patterns(text)
    assert [pattern["code"] for pattern in patterns] == [
        "cuda_oom",
        "kv_cache_insufficient",
        "oom_killed",
        "nccl_error",
    ]
    assert len(patterns[0]["evidence"]) == 220


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword", ["req-B", "req-C", "req-A"])
async def test_log_patterns_follow_keyword_before_clipping(keyword):
    def handler(request):
        if request.url.path == _LOGS_PATH:
            return httpx.Response(200, text="req-A CUDA out of memory\nreq-B success\n")
        return httpx.Response(502)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(
            api,
            7,
            keyword=keyword,
            log_round="current",
            redact=redact_text,
            max_bytes=14,
        )
    if keyword == "req-A":
        assert result["detected_patterns"][0]["code"] == "cuda_oom"
    else:
        assert "detected_patterns" not in result
        assert result["text"] == ("req-B success" if keyword == "req-B" else "")


@pytest.mark.asyncio
async def test_fetch_logs_detects_redacted_faults_before_excerpt_truncation():
    def handler(request):
        if request.url.path == _LOGS_PATH:
            return httpx.Response(
                200,
                text="CUDA out of memory token=private-value\n"
                + "\n".join(f"heartbeat {i}" for i in range(100)),
            )
        return httpx.Response(502)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await fetch_model_instance_logs(
            api, 7, max_bytes=50, redact=redact_text
        )

    assert "CUDA" not in result["text"]
    assert result["truncated"]
    assert result["detected_patterns"][0]["code"] == "cuda_oom"
    assert (
        result["detected_patterns"][0]["evidence"] == "CUDA out of memory token=••••••"
    )
    assert "private-value" not in json.dumps(result)


_INSPECT_DIAGNOSTICS = partial(
    inspect_model_diagnostics,
    read_json=_read,
    gpu_summary=_gpu_summary,
    worker_summary=_worker_summary,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,running,identity",
    [
        (
            {},
            {"backend": "vllm-router", "backend_version": "0.1.17"},
            ("vllm-router", "0.1.17"),
        ),
        (
            {"backend": "saved", "backend_version": "v1"},
            {"backend": "active"},
            ("active", None),
        ),
        (
            {
                "backend": "custom",
                "backend_version": "v2",
                "backend_parameters": ["--log-level=info"],
            },
            None,
            ("custom", "v2"),
        ),
        ({}, None, (None, None)),
        ({"name": "kv-conductor"}, None, (None, None)),
    ],
)
async def test_auxiliary_role_diagnosis_uses_running_identity_without_engine_flags(
    role, running, identity
):
    role = {"name": "router", **role}
    instance = {"id": 7, "model_id": 1, "role": role["name"], "state": "error"}
    model = {
        "id": 1,
        "backend": "vLLM",
        "backend_version": "0.13.0",
        "backend_parameters": ["--max-model-len=8192"],
        "env": {"NCCL_DEBUG": "INFO"},
        "roles": [role],
        "pd_running_plan": {"roles": {"router": running}} if running else None,
    }

    async def read(api, path, **kwargs):
        return model if path == "/models/1" else {"items": [instance]}

    result = await _INSPECT_DIAGNOSTICS(
        None, model_id=1, read_json=read, include_logs=False
    )
    summary = result["model"]
    assert (summary.get("backend"), summary.get("backend_version")) == identity
    assert summary.get("backend_parameters") == role.get("backend_parameters")
    if role["name"] == "kv-conductor":
        assert "env" not in summary


@pytest.mark.asyncio
async def test_composite_diagnostics_concurrent_reads_redaction_and_bounded_instances():
    first_reads = set()
    first_ready = asyncio.Event()
    focus_reads = set()
    focus_ready = asyncio.Event()
    instance_reads = 0
    record_source = Mock()
    instances = [
        {
            "id": i,
            "model_id": 1,
            "role": "decode",
            "state": "running",
            "worker_id": 3,
            "gpu_indexes": [1],
        }
        for i in range(8, 108)
    ] + [
        {"id": 6, "model_id": 1, "state": "starting", "restarting_since": "now"},
        {
            "id": 7,
            "model_id": 1,
            "role": "decode",
            "state": "error",
            "worker_id": 3,
            "gpu_indexes": [0],
            "state_message": "NCCL error role-secret",
            "cluster_id": None,
        },
    ]

    async def barrier(reads, ready, name):
        reads.add(name)
        if len(reads) == 3:
            ready.set()
        await ready.wait()

    async def metrics(model_id):
        assert model_id == 1
        await barrier(first_reads, first_ready, "metrics")
        return {"available": True, "message": "password=metrics-secret model-secret"}

    async def handler(request):
        nonlocal instance_reads
        assert request.headers["x-organization-id"] == "10"
        path = request.url.path
        if path == "/v2/models/1":
            await barrier(first_reads, first_ready, "model")
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "cluster_id": 2,
                    "state": "degraded",
                    "backend": "vllm",
                    "state_message": "model-secret",
                    "env": {"HF_TOKEN": "model-secret"},
                    "role_status": {"decode": {"message": "role-secret"}},
                    "degradations": [{"message": "password=degradation-secret"}],
                    "roles": [
                        {
                            "name": "decode",
                            "backend": "sglang",
                            "env": {"API_KEY": "role-secret"},
                            "backend_parameters": ["--token", "parameter-secret"],
                        }
                    ],
                },
            )
        if path == "/v2/model-instances":
            instance_reads += 1
            params = request.url.params
            assert params["model_id"] == "1"
            await barrier(first_reads, first_ready, "instances")
            rows = instances
            if int(params.get("page", 1)) > 0:
                rows = instances[: int(params.get("perPage", 100))]
            return httpx.Response(200, json={"items": rows})
        if path == "/v2/workers/3":
            await barrier(focus_reads, focus_ready, "worker")
            return httpx.Response(
                200, json={"id": 3, "name": "model-secret", "status": {}}
            )
        if path == "/v2/gpu-devices":
            assert request.url.params["cluster_id"] == "2"
            await barrier(focus_reads, focus_ready, "gpus")
            return httpx.Response(
                200,
                json={
                    "items": [
                        _gpu(3, 0, "role-secret", "8.0", 38),
                        _gpu(3, 1, "A100", "8.0", 10),
                    ]
                },
            )
        pytest.fail(f"Unexpected JSON request: {path}")

    async def log_handler(request):
        if request.url.path == _LOGS_PATH:
            await barrier(focus_reads, focus_ready, "logs")
            return httpx.Response(
                200, text="CUDA out of memory role-secret token=log-secret"
            )
        assert request.url.path == _OPTIONS_PATH
        return httpx.Response(502)

    async with (
        httpx.AsyncClient(
            base_url="http://assistant.test",
            transport=httpx.MockTransport(handler),
            headers={"x-organization-id": "10"},
        ) as api,
        httpx.AsyncClient(
            base_url="http://logs.test", transport=httpx.MockTransport(log_handler)
        ) as log_api,
        asyncio.timeout(2),
    ):
        result = await _INSPECT_DIAGNOSTICS(
            api,
            model_id=1,
            metrics_fetcher=metrics,
            record_source=record_source,
            log_api=log_api,
        )

    assert first_reads == {"model", "instances", "metrics"}
    assert focus_reads == {"worker", "gpus", "logs"}
    assert instance_reads == 1
    assert result["instance_counts"] == {"running": 100, "starting": 1, "error": 1}
    assert len(result["instances"]) == 12
    assert [row["id"] for row in result["instances"][:2]] == [7, 6]
    assert result["focus_instance"]["id"] == 7
    assert result["model"]["backend"] == "sglang"
    assert result["model"]["backend_parameters"] == ["--token", "••••••"]
    assert result["healthy_sibling_diff"]["sibling"]["instance_id"] == 8
    assert result["healthy_sibling_diff"]["target"]["gpus"][0]["free_gib"] == 2
    assert {pattern["code"] for pattern in result["detected_patterns"]} == {
        "cuda_oom",
        "nccl_error",
    }
    assert result["logs"]["available"]
    assert result["metrics"]["available"]
    record_source.assert_called_once()
    serialized = json.dumps(result)
    for secret in (
        "model-secret",
        "role-secret",
        "parameter-secret",
        "degradation-secret",
        "log-secret",
        "metrics-secret",
    ):
        assert secret not in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state, restarting, explicit, include_logs, include_metrics, expected_logs",
    [
        ("running", False, False, True, True, False),
        ("running", False, True, True, False, True),
        ("running", True, False, True, True, True),
        ("error", False, False, False, False, False),
        ("pending", False, False, True, True, True),
    ],
)
async def test_composite_diagnostics_optional_reads_and_explicit_focus(
    state, restarting, explicit, include_logs, include_metrics, expected_logs
):
    instance = {
        "id": 7,
        "model_id": 1,
        "state": state,
        "restarting_since": "now" if restarting else None,
        "state_message": "context " * 100
        + "Address already in use password=state-secret",
    }
    paths = []
    metrics = AsyncMock(side_effect=RuntimeError("private upstream message"))

    def handler(request):
        paths.append(request.url.path)
        if request.url.path == "/v2/model-instances/7":
            return httpx.Response(200, json=instance)
        if request.url.path == "/v2/models/1":
            return httpx.Response(200, json={"id": 1})
        assert request.url.path == "/v2/model-instances"
        # The explicit focus may fall outside the first page.
        return httpx.Response(200, json={"items": [] if explicit else [instance]})

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await _INSPECT_DIAGNOSTICS(
            api,
            instance_id=7 if explicit else None,
            model_id=None if explicit else 1,
            include_logs=include_logs,
            include_metrics=include_metrics,
            metrics_fetcher=metrics,
        )

    assert result["focus_instance"]["id"] == 7
    assert len(result["focus_instance"]["state_message"]) <= 500
    assert ("logs" in result) is expected_logs
    if expected_logs:
        assert result["logs"]["available"] is False
    assert ("metrics" in result) is include_metrics
    assert metrics.await_count == int(include_metrics)
    if include_metrics:
        assert result["metrics"] == {"available": False}
    assert paths.count("/v2/model-instances") == 1
    assert paths[0] == ("/v2/model-instances/7" if explicit else "/v2/models/1")
    assert result["detected_patterns"][0]["code"] == "port_conflict"
    assert "secret" not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("log_round", ["auto", "previous"])
async def test_composite_diagnostics_keeps_previous_failure_separate(log_round):
    recovered = {"id": 7, "worker_id": 3, "state": "running", "restart_count": 2}
    healthy = {**recovered, "id": 8, "restart_count": 0}
    calls = []

    def handler(request):
        path = request.url.path
        if path == "/v2/model-instances":
            return httpx.Response(200, json={"items": [healthy, recovered]})
        if path == "/v2/models/1":
            return httpx.Response(200, json={"id": 1, "state": "running"})
        if path == _OPTIONS_PATH:
            return _log_options_response()
        if path == _LOGS_PATH:
            previous = request.url.params.get("previous") == "true"
            calls.append(previous)
            return httpx.Response(
                200, text="CUDA out of memory" if previous else "New Engine ready"
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        result = await _INSPECT_DIAGNOSTICS(api, model_id=1, log_round=log_round)

    assert result["focus_instance"]["id"] == 7
    assert result["focus_instance"]["state"] == "running"
    assert "detected_patterns" not in result
    logs = result["logs"]
    if log_round == "auto":
        assert calls == [False, True]
        assert logs["text"] == "New Engine ready"
        assert "detected_patterns" not in logs
        logs = logs["previous_logs"]
    else:
        assert calls == [True]
    assert logs["log_round"] == "previous"
    assert logs["detected_patterns"][0]["code"] == "cuda_oom"


@pytest.mark.asyncio
async def test_composite_diagnostics_empty_model_and_required_identifier():
    read = AsyncMock(side_effect=[{"id": 1}, {"items": []}])
    result = await _INSPECT_DIAGNOSTICS(None, read_json=read)
    assert result == {"error": "Specify model_id or instance_id."}
    read.assert_not_awaited()
    result = await _INSPECT_DIAGNOSTICS(None, model_id=1, read_json=read)
    assert result == {"model": {"id": 1}, "instance_counts": {}, "instances": []}


@pytest.mark.asyncio
async def test_composite_diagnostics_rejects_mismatched_model_and_instance():
    read = AsyncMock(return_value={"id": 7, "model_id": 2})
    result = await _INSPECT_DIAGNOSTICS(None, model_id=1, instance_id=7, read_json=read)
    assert result == {"error": "The instance does not belong to the specified model."}
    read.assert_awaited_once_with(None, "/model-instances/7")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404])
async def test_composite_diagnostics_propagates_required_read_errors(status):
    def handler(request):
        return httpx.Response(status)

    async with httpx.AsyncClient(
        base_url="http://assistant.test", transport=httpx.MockTransport(handler)
    ) as api:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await _INSPECT_DIAGNOSTICS(api, model_id=1)
    assert error.value.response.status_code == status
