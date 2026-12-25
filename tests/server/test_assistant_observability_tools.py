import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from starlette.requests import Request

from gpustack.api.tenant import TenantContext
from gpustack.schemas.assistant import AssistantChatRequest
from gpustack.schemas.model_provider import DeepseekConfig
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.server.assistant_model import AssistantModelSession
from gpustack.server import (
    assistant_diagnosis,
    assistant_router,
    assistant_source,
    assistant_optimization,
)
from gpustack.server.assistant_stream import StreamingASGITransport
from gpustack.server.assistant_runtime import run_assistant_chat
from gpustack.server.assistant_tools import AssistantTools

_TRACE_ID = "8bc05f8273a7a8aa92f61b96365b57b5"
_ENTRY_SPAN_ID = "036464a87abc382e"
_TRACE_PATH = "/v2/models/4/request-traces"
_DETAIL_PATH = f"{_TRACE_PATH}/{_TRACE_ID}"
_TRACE_URL = f"http://81.85.2.218{_DETAIL_PATH}?entry_span_id={_ENTRY_SPAN_ID}"
_CAPABILITIES = {"tracing_enabled": True, "trace_query_configured": True}
_MODEL_TOOLS = {"inspect_request_trace", "lookup_request_traces", "get_model_metrics"}
_SYSTEM_TOOLS = {
    "inspect_system_health",
    "query_system_logs",
    "inspect_gpustack_source",
}


def _tools(
    org_role=OrgRole.OWNER,
    *,
    admin=False,
    kind=PrincipalType.USER,
    headers=(),
):
    return AssistantTools(
        Request({"type": "http", "app": None, "headers": list(headers)}),
        TenantContext(
            user=Principal(id=11, name="assistant-tester", kind=kind),
            is_platform_admin=admin,
            current_principal_id=2,
            org_role=org_role,
        ),
    )


def _chat(mode="auto"):
    mentions = []
    if mode == "deployment_ops":
        mode = "auto"
        mentions = [{"kind": "deployment", "id": 4}]
    return AssistantChatRequest(
        messages=[{"role": "user", "content": "Please check the deployment."}],
        selection={"source": "provider", "provider_id": 1, "model": "fixture"},
        mode=mode,
        mentions=mentions,
    )


def _api(*responses):
    pending = iter(responses)
    requested = []

    def read(request: httpx.Request) -> httpx.Response:
        path, params, payload = next(pending)
        assert request.method == "GET"
        assert request.url.host == "assistant.internal"
        assert request.url.path == path
        assert dict(request.url.params) == params
        requested.append(path)
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient(
        base_url="http://assistant.internal", transport=httpx.MockTransport(read)
    )
    return client, requested


@pytest.mark.asyncio
@pytest.mark.parametrize("url_argument", ["trace_url", "url"])
async def test_inspect_request_trace_resolves_url_to_local_api(url_argument):
    owner = _tools()
    api, requested = _api(
        (f"{_TRACE_PATH}/capabilities", {}, _CAPABILITIES),
        (
            _DETAIL_PATH,
            {"entry_span_id": _ENTRY_SPAN_ID},
            {
                "request": {
                    "trace_id": _TRACE_ID,
                    "entry_span_id": _ENTRY_SPAN_ID,
                    "request_id": "request-4",
                    "duration_ms": 220,
                    "has_engine": False,
                },
                "spans": [],
                "span_count": 0,
            },
        ),
    )
    async with api:
        result = await owner.call_stateless_tool(
            api, "inspect_request_trace", {url_argument: _TRACE_URL}
        )

    assert result["found"] is True
    assert result["model_id"] == 4
    assert result["request"]["duration_ms"] == 220
    assert result["log_lookup_hints"]["request_id"] == "request-4"
    assert requested == [f"{_TRACE_PATH}/capabilities", _DETAIL_PATH]
    assert owner.sources[_DETAIL_PATH.removeprefix("/v2")].name == _DETAIL_PATH


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["router", "engine"])
async def test_inspect_native_entry_from_lookup(scope):
    owner = _tools()
    ids = {
        "trace_id": _TRACE_ID,
        "entry_span_id": _ENTRY_SPAN_ID,
        "request_id": "native",
    }
    row = {**ids, "observation_source": scope, "duration_ms": 20}
    scopes = (
        ["platform", "router"]
        if scope == "router"
        else ["platform", "router", "engine"]
    )
    api, _ = _api(
        (f"{_TRACE_PATH}/capabilities", {}, _CAPABILITIES),
        *[
            (
                _TRACE_PATH,
                {"scope": source, "q": "native", "window": "24h", "page_size": "10"},
                {"items": [row] if source == scope else []},
            )
            for source in scopes
        ],
        (f"{_TRACE_PATH}/capabilities", {}, _CAPABILITIES),
        (
            _DETAIL_PATH,
            {"scope": scope, "entry_span_id": _ENTRY_SPAN_ID, "request_id": "native"},
            {"request": {**row, "has_engine": True}, "spans": [], "span_count": 0},
        ),
    )
    async with api:
        page = await owner.call_stateless_tool(
            api, "lookup_request_traces", {"model_id": 4, "query": "native"}
        )
        item = page["items"][0]
        result = await owner.call_stateless_tool(
            api,
            "inspect_request_trace",
            {
                "model_id": 4,
                "scope": item["observation_source"],
                **{k: item[k] for k in ids},
            },
        )
    assert result["request"]["observation_source"] == scope
    assert result["request"]["entry_span_id"] == _ENTRY_SPAN_ID


@pytest.mark.asyncio
async def test_lookup_request_traces_forwards_one_bounded_page():
    owner = _tools()
    item = {"trace_id": _TRACE_ID, "request_id": "request-4", "status_code": 503}
    api, requested = _api(
        (f"{_TRACE_PATH}/capabilities", {}, _CAPABILITIES),
        (
            _TRACE_PATH,
            {
                "q": "request-4",
                "scope": "router",
                "http_status": "5xx",
                "instance_id": "7",
                "window": "24h",
                "start": "100",
                "end": "200",
                "page_size": "1",
            },
            {"items": [item], "next_cursor": "unused-cursor"},
        ),
    )
    async with api:
        result = await owner.call_stateless_tool(
            api,
            "lookup_request_traces",
            {
                "model_id": 4,
                "q": "request-4",
                "scope": "router",
                "http_status": "5xx",
                "instance_id": 7,
                "start": 100,
                "end": 200,
                "limit": 1,
            },
        )

    assert result["items"] == [item]
    assert result["has_more"] is True
    assert requested == [f"{_TRACE_PATH}/capabilities", _TRACE_PATH]


@pytest.mark.asyncio
async def test_get_model_metrics_summarizes_filtered_series():
    owner = _tools()
    api, _ = _api(
        (
            "/v2/models/4/metrics",
            {"window": "1h", "role": "decode", "instance_ids": "7,8"},
            {"metrics": {"ttft": {"series": [{"points": [[100, 0.2], [101, 0.4]]}]}}},
        ),
    )
    async with api:
        result = await owner.call_stateless_tool(
            api,
            "get_model_metrics",
            {"model_id": 4, "role": "decode", "instance_ids": [7, 8]},
        )

    assert result["available"] is True
    assert result["metrics"]["ttft"]["series"][0]["avg"] == 0.3


@pytest.mark.asyncio
async def test_inspect_system_health_returns_platform_snapshot():
    admin = _tools(admin=True, org_role=OrgRole.MEMBER)
    health = {
        "database": {"ok": True},
        "event_bus": {"full_queues": 2},
        "workers": {"unhealthy_workers": [{"id": id_} for id_ in range(1, 7)]},
    }
    api, _ = _api(("/v2/system/health", {}, health))
    async with api:
        result = await admin.call_stateless_tool(api, "inspect_system_health", {})

    assert result["available"] is True
    assert result["database"]["ok"] is True
    assert result["event_bus"]["full_queues"] == 2
    assert (
        result["workers"]["unhealthy_workers"]
        == health["workers"]["unhealthy_workers"][:5]
    )


@pytest.mark.asyncio
async def test_query_system_logs_redacts_plaintext_credentials():
    secrets = ("auth-secret-value", "cookie-secret-value", "api-key-secret-value")
    admin = _tools(
        admin=True,
        headers=(
            (b"authorization", f"Bearer {secrets[0]}".encode()),
            (b"cookie", f"gpustack_session={secrets[1]}".encode()),
        ),
    )
    admin.headers["x-api-key"] = secrets[2]
    message = f"model failed ({', '.join(secrets)})"
    api, _ = _api(
        (
            "/v2/system/logs",
            {
                "service": "gpustack.worker",
                "severity": "ERROR",
                "request_id": "request-4",
                "window": "15m",
                "limit": "80",
            },
            {"available": True, "entries": [{"message": message}], "window": "15m"},
        )
    )
    async with api:
        result = await admin.call_stateless_tool(
            api,
            "query_system_logs",
            {
                "service": "gpustack.worker",
                "severity": "ERROR",
                "request_id": "request-4",
            },
        )

    assert result["available"] is True
    assert "model failed" in json.dumps(result)
    assert all(secret not in json.dumps(result) for secret in secrets)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "admin", "kind", "denied"),
    [
        (OrgRole.OWNER, False, PrincipalType.USER, _SYSTEM_TOOLS),
        (OrgRole.MEMBER, False, PrincipalType.USER, _SYSTEM_TOOLS | _MODEL_TOOLS),
        (OrgRole.OWNER, True, PrincipalType.SYSTEM, _SYSTEM_TOOLS | _MODEL_TOOLS),
    ],
)
async def test_observability_permissions_apply_to_both_dispatch_paths(
    role, admin, kind, denied
):
    caller = _tools(role, admin=admin, kind=kind)
    api, requested = _api()
    async with api:
        for name in sorted(denied):
            permission = (
                "platform administrator"
                if name in _SYSTEM_TOOLS
                else "organization owner"
            )
            stateless = await caller.call_stateless_tool(api, name, {})
            chat = await caller._execute_tool(api, name, {}, _chat())
            assert permission in stateless["error"]
            assert chat == stateless
    assert requested == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("inspect_request_trace", {"trace_url": "too long" * 65}),
        ("inspect_request_trace", {"trace_url": _TRACE_URL, "scope": "invalid"}),
        ("lookup_request_traces", {"model_id": 4, "limit": 11}),
        ("lookup_request_traces", {"model_id": 4, "outcome": "error"}),
        ("lookup_request_traces", {"model_id": 4, "http_status": "error"}),
        ("get_model_metrics", {"model_id": 4, "role": "worker"}),
        ("inspect_system_health", {"extra": True}),
        ("query_system_logs", {"limit": 101}),
        ("inspect_model_diagnostics", {}),
        ("inspect_model_diagnostics", {"model_id": 0}),
        ("lookup_runtime_config", {"query": "port", "limit": 21}),
        ("inspect_gpustack_source", {"mode": "keyword"}),
        ("inspect_gpustack_source", {"mode": "location", "location": " "}),
    ],
)
async def test_observability_argument_validation_precedes_api_read(name, arguments):
    api, requested = _api()
    async with api:
        result = await _tools(admin=True).call_stateless_tool(api, name, arguments)
    assert result["error"] == "Invalid arguments or configuration."
    assert requested == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "role", "admin", "expected"),
    [
        ("auto", OrgRole.OWNER, True, _MODEL_TOOLS | _SYSTEM_TOOLS),
        ("auto", OrgRole.OWNER, False, _MODEL_TOOLS),
        ("troubleshoot", OrgRole.OWNER, True, _MODEL_TOOLS | _SYSTEM_TOOLS),
        ("troubleshoot", OrgRole.OWNER, False, _MODEL_TOOLS),
        ("troubleshoot", OrgRole.MEMBER, False, set()),
        ("deployment_ops", OrgRole.OWNER, True, _MODEL_TOOLS | _SYSTEM_TOOLS),
        ("deployment_ops", OrgRole.OWNER, False, _MODEL_TOOLS),
        ("optimize", OrgRole.OWNER, True, _MODEL_TOOLS),
        ("deploy", OrgRole.OWNER, True, set()),
    ],
)
async def test_chat_advertises_observability_tools_by_mode_and_permissions(
    monkeypatch, mode, role, admin, expected
):
    caller = _tools(role, admin=admin)
    monkeypatch.setattr(
        assistant_router,
        "model_request",
        AsyncMock(
            return_value=ModelResponse(
                parts=[
                    TextPart(
                        json.dumps(
                            {"domains": ["troubleshoot", "optimize", "admin_ops"]}
                        )
                    )
                ]
            )
        ),
    )
    monkeypatch.setattr(
        caller, "_hydrate_resource_mention", AsyncMock(return_value={"id": 4})
    )
    monkeypatch.setattr(caller, "_deployable_clusters", AsyncMock(return_value=[]))

    def reply(_messages, info):
        names = {tool.name for tool in info.function_tools}
        assert names & (_MODEL_TOOLS | _SYSTEM_TOOLS) == expected
        return ModelResponse(parts=[TextPart("Checked tool availability.")])

    session = AssistantModelSession(
        FunctionModel(reply), DeepseekConfig(type="deepseek")
    )
    result = await run_assistant_chat(caller, session, "fixture", _chat(mode))
    assert result.message == "Checked tool availability."


@pytest.mark.asyncio
@pytest.mark.parametrize("stateless", [False, True])
@pytest.mark.parametrize("member", [False, True])
async def test_model_diagnostics_uses_authorized_client_and_optional_metrics(
    monkeypatch, member, stateless
):
    caller = _tools(OrgRole.MEMBER if member else OrgRole.OWNER)
    metrics = AsyncMock(return_value={"available": True})
    monkeypatch.setattr(assistant_optimization, "fetch_model_metrics", metrics)
    api, paths = _api(
        ("/v2/models/4", {}, {"id": 4, "name": "Visible", "state": "error"}),
        ("/v2/model-instances", {"model_id": "4", "page": "0"}, {"items": []}),
    )
    args = {"model_id": 4, "include_logs": False}
    async with api:
        if stateless:
            result = await caller.call_stateless_tool(
                api, "inspect_model_diagnostics", args
            )
        else:
            result = await caller._execute_tool(
                api,
                "inspect_model_diagnostics",
                args,
                _chat(),
            )
    if member:
        assert "organization owner" in result["error"]
        assert paths == []
        metrics.assert_not_awaited()
        return
    assert result["model"]["id"] == 4
    assert paths == ["/v2/models/4", "/v2/model-instances"]
    metrics.assert_awaited_once()
    assert metrics.await_args.kwargs["model_id"] == 4
    assert metrics.await_args.kwargs["window"] == "1h"
    assert result["metrics"]["available"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster_id", [None, 2])
async def test_member_cluster_context_searches_catalog_without_owner_apis(cluster_id):
    caller = _tools(OrgRole.MEMBER)
    entry = {"id": 3, "name": "Qwen"}
    responses = [
        (
            "/v2/model-sets",
            {"perPage": "5", "search": "Qwen"},
            {"items": [entry], "pagination": {"total": 1}},
        )
    ]
    if cluster_id:
        responses = [
            ("/v2/clusters/2", {}, {"id": 2}),
            ("/v2/inference-backends/list", {"cluster_id": "2"}, {"items": []}),
            *responses,
            (
                "/v2/model-sets/3/specs",
                {"cluster_id": "2", "perPage": "50"},
                {"items": [], "pagination": {"total": 0}},
            ),
        ]
    api, paths = _api(*responses)
    async with api:
        context = await caller.call_stateless_tool(
            api,
            "inspect_cluster_context",
            {"model_query": "Qwen", "cluster_id": cluster_id},
        )
    assert paths == [path for path, _, _ in responses]
    assert context["target_cluster_id"] == cluster_id
    assert context["catalog"][0]["name"] == "Qwen"
    assert context["clusters"] == []
    assert "model_files" not in context


@pytest.mark.asyncio
@pytest.mark.parametrize("stateless", [False, True])
@pytest.mark.parametrize(
    "name,args",
    [
        ("lookup_runtime_config", {"query": "port"}),
        ("inspect_gpustack_source", {"mode": "keyword", "keyword": "scheduling"}),
    ],
)
async def test_source_tools_await_async_handlers(monkeypatch, stateless, name, args):
    handler = AsyncMock(return_value={"available": True, "total_matches": 1})
    monkeypatch.setattr(assistant_source, name, handler)
    caller = _tools(admin=name == "inspect_gpustack_source")
    api, requested = _api()
    async with api:
        if stateless:
            result = await caller.call_stateless_tool(api, name, args)
        else:
            result = await caller._execute_tool(api, name, args, _chat())
    assert result == handler.return_value
    handler.assert_awaited_once()
    assert requested == []


@pytest.mark.asyncio
async def test_diagnostics_uses_streaming_log_transport_and_request_credentials(
    monkeypatch,
):
    caller = _tools(headers=[(b"authorization", b"Bearer private-key")])
    api, requested = _api()

    async def diagnose(client, **kwargs):
        assert client is api
        assert kwargs["read_json"] == caller._read
        assert isinstance(kwargs["log_api"]._transport, StreamingASGITransport)
        assert kwargs["log_api"].headers["authorization"] == "Bearer private-key"
        assert kwargs["secrets_fn"]({}) == ("private-key",)
        kwargs["record_source"]("/model-instances/7/logs", "Bounded logs")
        return {"available": True}

    monkeypatch.setattr(assistant_diagnosis, "inspect_model_diagnostics", diagnose)
    async with api:
        result = await caller.call_stateless_tool(
            api, "inspect_model_diagnostics", {"instance_id": 7}
        )
    assert result["available"]
    assert (
        caller.sources["/model-instances/7/logs"].name == "/v2/model-instances/7/logs"
    )
    assert requested == []


@pytest.mark.asyncio
async def test_diagnostics_keep_runtime_values_and_mask_credentials():
    owner = _tools(headers=[(b"cookie", b"theme=dark; gpustack_session=session-value")])
    row = {
        "id": 4,
        "name": "demo",
        "source": "local_path",
        "local_path": "/fixture",
        "state": "error",
        "state_message": (
            "NCCL error INFO dark session-value hidden-value\n"
            "Authorization: Basic fixture-basic\nBearer private-key\n"
            "gpustack_example_fixturekey\nLast"
        ),
        "backend_parameters": ["--tensor-parallel-size=1", "--max-tokens=32"],
        "env": {
            "VLLM_USE_V1": "1",
            "LOG_LEVEL": "error",
            "NCCL_DEBUG": "INFO",
            "HF_TOKEN": "hidden-value",
            "VLLM_ENDPOINT": "https://example.test/hidden-value",
            "CUSTOM_SWITCH": "1",
        },
    }
    api, _ = _api(
        ("/v2/models/4", {}, row),
        ("/v2/models/4", {}, row),
        ("/v2/model-instances", {"model_id": "4", "page": "0"}, {"items": []}),
    )
    async with api:
        config = await owner.call_stateless_tool(
            api, "get_model_config", {"model_id": 4}
        )
        result = await owner.call_stateless_tool(
            api, "inspect_model_diagnostics", {"model_id": 4, "include_metrics": False}
        )
    model = result["model"]
    assert model["state"] == "error"
    assert model["state_message"].startswith("NCCL error INFO dark")
    assert result["detected_patterns"][0]["code"] == "nccl_error"
    for view in (config, model):
        assert view["env"] == {
            **row["env"],
            "HF_TOKEN": "••••••",
            "VLLM_ENDPOINT": "••••••",
            "CUSTOM_SWITCH": "••••••",
        }
        assert view["backend_parameters"] == row["backend_parameters"]
    assert model["state_message"].endswith("\nLast")
    for secret in (
        "session-value",
        "hidden-value",
        "fixture-basic",
        "private-key",
        "fixturekey",
    ):
        assert secret not in str((result, config))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [TimeoutError("private endpoint"), httpx.ConnectError("private endpoint")]
)
async def test_platform_read_failures_do_not_expose_transport_details(
    monkeypatch, error
):
    caller = _tools()
    monkeypatch.setattr(caller, "_read", AsyncMock(side_effect=error))
    for chat in (_chat(), None):
        result = await caller._execute_tool(
            None, "get_deployments", {"model_id": 4}, chat
        )
        assert "error" in result
        assert "private endpoint" not in str(result)
