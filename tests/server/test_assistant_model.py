import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest
from fastapi import FastAPI
from google import genai
from google.genai.errors import APIError as GoogleAPIError
from pydantic_ai.messages import (
    ModelRequest,
    ThinkingPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from gpustack.api.exceptions import (
    GatewayTimeoutException,
    ServiceUnavailableException,
    register_handlers,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import assistant as assistant_routes
from gpustack.schemas.assistant import AssistantDeployment
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import assistant_model
from gpustack.server.assistant_model import (
    assistant_model_settings,
    open_assistant_model,
    test_assistant_model as probe_model,
)
from gpustack.server.assistant_stream import StreamingASGITransport


def _provider(config, *, tokens=("test-key",), **kwargs):
    return ModelProvider.model_validate(
        {"name": "mock", "config": config, "api_tokens": list(tokens), **kwargs}
    )


def _mock_provider(monkeypatch, handler):
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(handler), trust_env=False
    )
    monkeypatch.setattr(assistant_model, "_provider_http_client", lambda _: client)
    return client


def test_json_request_handles_missing_content_length():
    request = httpx2.Request("POST", "https://model.test", json={"stream": False})
    del request.headers["content-length"]

    rebuilt = assistant_model._json_request(request, {"stream": True})

    assert json.loads(rebuilt.content) == {"stream": True}
    assert int(rebuilt.headers["content-length"]) == len(rebuilt.content)
    assert "content-length" not in request.headers


def _chat_reply(message=None, *, finish_reason="tool_calls", **fields):
    if message is None:
        message = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_resource",
                    "type": "function",
                    "function": {"name": "get_resources", "arguments": "{}"},
                }
            ],
        }
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "mock",
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            **fields,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, name, url, token_field",
    [
        (
            {"type": "openai"},
            "gpt-5.4",
            "https://api.openai.com/v1/chat/completions",
            "max_completion_tokens",
        ),
        (
            {"type": "openai", "openaiCustomUrl": "https://custom.test/gateway/v2/"},
            "gpt-6",
            "https://custom.test/gateway/v2/chat/completions",
            "max_completion_tokens",
        ),
        (
            {"type": "groq"},
            "llama",
            "https://api.groq.com/openai/v1/chat/completions",
            "max_completion_tokens",
        ),
        (
            {"type": "doubao", "doubaoDomain": "custom.test:8443"},
            "endpoint",
            "https://custom.test:8443/api/v3/chat/completions",
            "max_tokens",
        ),
        (
            {"type": "fireworks"},
            "qwen",
            "https://api.fireworks.ai/inference/v1/chat/completions",
            "max_tokens",
        ),
        (
            {"type": "zhipuai"},
            "glm",
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            "max_tokens",
        ),
        (
            {
                "type": "ollama",
                "ollamaServerHost": "mock.test",
                "ollamaServerPort": 11434,
            },
            "model",
            "http://mock.test:11434/v1/chat/completions",
            "max_tokens",
        ),
    ],
)
async def test_chat_completions_provider_probe(
    monkeypatch, config, name, url, token_field
):
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "Cookie: SDK-secret\nX-Extra: private\nHost: invalid.test",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    requests = []

    def handler(request):
        requests.append(request)
        assert str(request.url) == url
        assert request.headers["host"] == request.url.netloc.decode("ascii")
        assert request.headers.get("authorization") == "Bearer test-key"
        assert "cookie" not in request.headers
        assert "x-extra" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == name
        assert body[token_field] == 4096
        assert body["tool_choice"] == "auto"
        assert body["tools"][0]["function"]["name"] == "get_resources"
        return _chat_reply()

    client = _mock_provider(monkeypatch, handler)
    await probe_model(None, _provider(config), name)
    assert len(requests) == 1
    assert client.is_closed


@pytest.mark.asyncio
async def test_keyless_provider_omits_sdk_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "ambient-admin-secret")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer ambient-custom")

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert "authorization" not in request.headers
        return _chat_reply()

    _mock_provider(monkeypatch, handler)
    await probe_model(None, _provider({"type": "openai"}, tokens=()), "gpt-5.4")


def _responses_reply(output, *, status="completed", incomplete_details=None):
    return httpx2.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 1700000000,
            "model": "gpt-6",
            "status": status,
            "incomplete_details": incomplete_details,
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
    )


def _response_tool_call():
    return {
        "id": "fc_test",
        "type": "function_call",
        "call_id": "call_resource",
        "name": "get_resources",
        "arguments": "{}",
        "status": "completed",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["gpt-5.6", "gpt-5.6-mini", "gpt-6", "gpt-6.1"])
async def test_official_responses_probe(monkeypatch, model_name):
    def handler(request):
        assert str(request.url) == "https://api.openai.com/v1/responses"
        body = json.loads(request.content)
        assert body["model"] == model_name
        assert body["tools"][0]["name"] == "get_resources"
        assert body["tool_choice"] == {"type": "function", "name": "get_resources"}
        assert body["max_output_tokens"] == 4096
        assert body["store"] is False
        assert body["reasoning"]["summary"] == "auto"
        return _responses_reply([_response_tool_call()])

    _mock_provider(monkeypatch, handler)
    await probe_model(None, _provider({"type": "openai"}), model_name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,retry",
    [
        ("Your organization must be verified to generate reasoning summaries.", True),
        ("Unsupported parameter: reasoning.summary", True),
        ("Unsupported parameter: reasoning.effort", False),
        ("Invalid input summary", False),
    ],
)
async def test_responses_probe_summary_rejection(monkeypatch, message, retry):
    requests = []

    async def send(self, request):
        requests.append(json.loads(await request.aread()))
        if len(requests) == 1:
            return httpx2.Response(400, json={"error": {"message": message}})
        return _responses_reply([_response_tool_call()])

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    target = _provider({"type": "openai"})
    if retry:
        await probe_model(None, target, "gpt-6")
        first, second = requests
        assert first.pop("reasoning") == {"summary": "auto"}
        assert second == first
    else:
        with pytest.raises(ServiceUnavailableException) as error:
            await probe_model(None, target, "gpt-6")
        assert "Upstream HTTP 400" in error.value.message
        assert len(requests) == 1


@pytest.mark.asyncio
async def test_responses_probe_stops_after_one_summary_retry(monkeypatch):
    requests = []

    async def send(self, request):
        requests.append(json.loads(request.content))
        return httpx2.Response(400, text="Unsupported parameter: reasoning.summary")

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    with pytest.raises(ServiceUnavailableException) as error:
        await probe_model(None, _provider({"type": "openai"}), "gpt-6")
    assert "Upstream HTTP 400" in error.value.message
    assert len(requests) == 2
    assert "reasoning" not in requests[1]


@pytest.mark.asyncio
async def test_official_responses_native_stream(monkeypatch):
    requests = []

    async def send(self, request):
        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer test-key"
        assert int(request.headers["content-length"]) == len(request.content)
        body = json.loads(request.content)
        assert body["stream"] is True
        requests.append(body)
        if len(requests) == 1:
            return httpx2.Response(400, text="Unsupported parameter: reasoning.summary")
        item = _response_tool_call()
        events = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "arguments": "", "status": "in_progress"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": item["id"],
                "output_index": 0,
                "delta": "{}",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": _responses_reply([item]).json()},
        ]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(
                f"data: {json.dumps({**event, 'sequence_number': index})}\n\n"
                for index, event in enumerate(events)
            ),
        )

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    target = _provider({"type": "openai"})
    async with open_assistant_model(None, target, "gpt-6", stream=True) as session:
        settings = assistant_model_settings(session)
        settings["openai_reasoning_effort"] = "low"
        for _ in range(2):
            async with session.model.request_stream(
                _chat_history(), settings, _tool_request_params()
            ) as response:
                async for _ in response:
                    pass
            (call,) = response.get().tool_calls
            assert call.tool_name == "get_resources"
            assert call.args_as_dict() == {}
    assert session.model.client.is_closed()
    first, retry, following = requests
    assert first["reasoning"] == {"effort": "low", "summary": "auto"}
    assert retry == following == {**first, "reasoning": {"effort": "low"}}


def _anthropic_reply(content, *, stop_reason="tool_use"):
    return httpx2.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 3},
        },
    )


_ANTHROPIC_CALL = {
    "id": "toolu_test",
    "type": "tool_use",
    "name": "get_resources",
    "input": {},
}


@pytest.mark.asyncio
async def test_anthropic_prefixed_probe_and_headers(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ambient-token")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Cookie: ambient-cookie")

    def handler(request):
        assert str(request.url) == "https://claude.test/prefix/v1/messages"
        assert request.headers["x-api-key"] == "test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        body = json.loads(request.content)
        assert body["max_tokens"] == 4096
        assert body["tools"][0]["name"] == "get_resources"
        return _anthropic_reply([_ANTHROPIC_CALL])

    _mock_provider(monkeypatch, handler)
    await probe_model(
        None,
        _provider({"type": "claude", "claudeCustomUrl": "https://claude.test/prefix"}),
        "claude-sonnet-4-6",
    )


@pytest.mark.asyncio
async def test_anthropic_native_stream(monkeypatch):
    def handler(request):
        assert request.url.path == "/v1/messages"
        assert json.loads(request.content)["stream"] is True
        events = [
            {
                "type": "message_start",
                "message": _anthropic_reply([], stop_reason=None).json(),
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Claude answer"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                for event in events
            ),
        )

    client = _mock_provider(monkeypatch, handler)
    target = _provider({"type": "claude"})
    async with open_assistant_model(
        None, target, "claude-sonnet-4-6", stream=True
    ) as session:
        async with session.model.request_stream(
            _chat_history(), assistant_model_settings(session), _tool_request_params()
        ) as response:
            async for _ in response:
                pass
        assert response.get().text == "Claude answer"
        assert response.get().finish_reason == "stop"
    assert client.is_closed


def _gemini_reply(parts, finish_reason="STOP"):
    return httpx2.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finishReason": finish_reason,
                }
            ],
        },
    )


@pytest.mark.asyncio
async def test_gemini_native_probe_preserves_other_config_urls(monkeypatch):
    target = _provider(
        {
            "type": "gemini",
            "apiVersion": "v1",
            "geminiThinkingBudget": 512,
            "geminiSafetySetting": {"HARM_CATEGORY_HARASSMENT": "BLOCK_ONLY_HIGH"},
        }
    )
    assert target.config.get_chat_url()[1] == "/v1beta/openai/chat/completions"

    def handler(request):
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1/models/gemini-test:generateContent"
        )
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["generationConfig"]["maxOutputTokens"] == 4096
        assert body["generationConfig"]["thinkingConfig"] == {"thinking_budget": 512}
        assert body["safetySettings"] == [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}
        ]
        declaration = body["tools"][0]["functionDeclarations"][0]
        assert declaration["name"] == "get_resources"
        return _gemini_reply([{"functionCall": {"name": "get_resources", "args": {}}}])

    client = _mock_provider(monkeypatch, handler)
    await probe_model(None, target, "gemini-test")
    assert client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, message",
    [
        ({"geminiThinkingBudget": 1.5}, "thinking budget must be an integer"),
        ({"geminiThinkingBudget": -2}, "thinking budget must be an integer"),
        (
            {"geminiSafetySetting": {"HARM_CATEGORY_HARASSMENT": "private-invalid"}},
            "invalid category or threshold",
        ),
    ],
)
async def test_gemini_rejects_invalid_settings_safely(monkeypatch, config, message):
    def handler(request):
        pytest.fail("Invalid Gemini settings should fail before the request")

    client = _mock_provider(monkeypatch, handler)
    with pytest.raises(ServiceUnavailableException) as error:
        await probe_model(None, _provider({"type": "gemini", **config}), "gemini-test")
    assert message in error.value.message
    assert "private-invalid" not in error.value.message
    assert client.is_closed


@pytest.mark.asyncio
async def test_gemini_native_stream(monkeypatch):
    def handler(request):
        assert request.url.path == "/v1beta/models/gemini-test:streamGenerateContent"
        assert request.url.params["alt"] == "sse"
        reply = _gemini_reply([{"text": "Gemini answer"}])
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {reply.text}\n\n",
        )

    client = _mock_provider(monkeypatch, handler)
    target = _provider({"type": "gemini"})
    async with open_assistant_model(
        None, target, "gemini-test", stream=True
    ) as session:
        async with session.model.request_stream(
            _chat_history(), assistant_model_settings(session), _tool_request_params()
        ) as response:
            async for _ in response:
                pass
        assert response.get().text == "Gemini answer"
        assert response.get().finish_reason == "stop"
    assert client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage, stream, expected",
    [
        ("http", False, "Assistant model request failed Upstream HTTP 503."),
        ("http", True, "The model request failed. Upstream HTTP 503."),
        ("event", True, "The model reported an error during streaming."),
        ("cleanup", False, "Assistant model request failed"),
        ("cleanup", True, "Assistant model request failed"),
    ],
)
async def test_gemini_route_errors_are_safe_and_close_clients(
    monkeypatch, caplog, stage, stream, expected
):
    caplog.set_level(logging.INFO)
    private_message = "private upstream diagnostics"
    private_key = "secret-test-provider-key"
    error_body = {
        "error": {
            "code": 503,
            "status": "UNAVAILABLE",
            "message": f"{private_message}: {private_key}",
        }
    }
    model_name = "gemini-test"

    async def handler(request):
        action = "streamGenerateContent" if stream else "generateContent"
        assert request.url.path == f"/v1beta/models/{model_name}:{action}"
        assert request.headers["x-goog-api-key"] == private_key
        if stage == "http":
            # Another SDK client can be finalized while this request is active.
            with genai.Client(vertexai=False, api_key="unrelated-test-key") as other:
                await other.aio.aclose()
            return httpx2.Response(503, json=error_body)
        reply = _gemini_reply(
            [{"text": "Partial answer"}],
            finish_reason=None if stage == "event" else "STOP",
        )
        if not stream:
            return reply
        frames = [reply.text]
        if stage == "event":
            frames.append(json.dumps(error_body))
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {frame}\n\n" for frame in frames),
        )

    client = _mock_provider(monkeypatch, handler)
    request_sdks = []
    closed = []

    def make_request_sdk(**kwargs):
        assert kwargs["http_options"].httpx_async_client is client
        sdk = genai.Client(**kwargs)
        request_sdks.append(sdk)
        close_sync = sdk.close
        close_async = sdk.aio.aclose

        def close_sdk_sync():
            close_sync()
            closed.append("sync")

        async def close_sdk_async():
            await close_async()
            closed.append("async")
            if stage == "cleanup":
                # PydanticAI does not own the session's SDK shutdown.
                raise GoogleAPIError(503, error_body)

        monkeypatch.setattr(sdk, "close", close_sdk_sync)
        monkeypatch.setattr(sdk.aio, "aclose", close_sdk_async)
        return sdk

    monkeypatch.setattr(
        assistant_model, "genai", SimpleNamespace(Client=make_request_sdk)
    )
    target = _provider({"type": "gemini"}, tokens=(private_key,))
    monkeypatch.setattr(
        assistant_routes, "_resolve_selection", AsyncMock(return_value=target)
    )
    app = FastAPI()
    app.include_router(assistant_routes.router)
    app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        user=Principal(id=5, name="assistant-tester", kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    register_handlers(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://assistant.test"
    ) as api:
        response = await api.post(
            "/chat/stream" if stream else "/chat",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
                "mode": "troubleshoot",
                "selection": {
                    "source": "provider",
                    "provider_id": 1,
                    "model": model_name,
                },
            },
        )
    if stream:
        assert response.status_code == 200
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        expected_events = [{"type": "error", "data": expected}]
        if stage in ("event", "cleanup"):
            expected_events.insert(0, {"type": "text", "data": "Partial answer"})
        assert events == expected_events
    else:
        assert response.status_code == 503
        assert response.json()["message"] == expected
    for secret in (private_message, private_key):
        assert secret not in response.text
        assert secret not in caplog.text
    assert len(request_sdks) == 1
    assert closed == ["async", "sync"]
    assert client.is_closed


def _tool_request_params():
    return ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name="get_resources",
                parameters_json_schema={"type": "object", "properties": {}},
            )
        ]
    )


def _chat_history():
    return [ModelRequest(parts=[UserPromptPart("Check resources")])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "protocol", ["anthropic", "deepseek", "openrouter", "responses", "gemini"]
)
async def test_provider_preserves_private_thinking_and_tool_replay(
    monkeypatch, protocol
):
    requests = []
    thinking = {
        "type": "thinking",
        "thinking": "private reasoning",
        "signature": "signed",
    }
    reasoning = {
        "id": "rs_test",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "private reasoning"}],
        "encrypted_content": "encrypted-reasoning",
    }
    detail = {
        "type": "reasoning.encrypted",
        "id": "rs_test",
        "format": "openai-responses-v1",
        "index": 0,
        "data": "encrypted-reasoning",
    }
    backends = {
        "anthropic": ("claude", "claude-sonnet-4-6"),
        "deepseek": ("deepseek", "deepseek-reasoner"),
        "openrouter": ("openrouter", "openai/gpt-5"),
        "responses": ("openai", "gpt-6"),
        "gemini": ("gemini", "gemini-3-flash-preview"),
    }
    provider_type, model_name = backends[protocol]

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            if protocol == "anthropic":
                return _anthropic_reply([thinking, _ANTHROPIC_CALL])
            if protocol == "responses":
                return _responses_reply([reasoning, _response_tool_call()])
            if protocol == "gemini":
                return _gemini_reply(
                    [
                        {"text": "private reasoning", "thought": True},
                        {
                            "functionCall": {"name": "get_resources", "args": {}},
                            "thoughtSignature": "c2lnbmVk",
                        },
                    ]
                )
            reply = _chat_reply().json()["choices"][0]["message"]
            if protocol == "openrouter":
                reply["reasoning_details"] = [detail]
                return _chat_reply(reply, provider="OpenAI")
            else:
                reply["reasoning_content"] = "private reasoning"
            return _chat_reply(reply)
        if protocol == "anthropic":
            assert body["messages"][-2]["content"][0] == thinking
            assert body["messages"][-1]["content"][0]["tool_use_id"] == "toolu_test"
            return _anthropic_reply(
                [{"type": "text", "text": "Done"}], stop_reason="end_turn"
            )
        if protocol == "responses":
            assert any(
                part.get("encrypted_content") == "encrypted-reasoning"
                for part in body["input"]
            )
            assert body["input"][-1]["call_id"] == "call_resource"
            return _responses_reply(
                [
                    {
                        "type": "message",
                        "id": "msg_test",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "Done", "annotations": []}
                        ],
                    }
                ]
            )
        if protocol == "gemini":
            model_parts = body["contents"][-2]["parts"]
            assert model_parts[-1]["thoughtSignature"] == "c2lnbmVk"
            assert (
                body["contents"][-1]["parts"][0]["functionResponse"]["name"]
                == "get_resources"
            )
            return _gemini_reply([{"text": "Done"}])
        assert body["messages"][-1]["tool_call_id"] == "call_resource"
        if protocol == "openrouter":
            assert body["messages"][-2]["reasoning_details"] == [detail]
            return _chat_reply(
                {"role": "assistant", "content": "Done"},
                finish_reason="stop",
                provider="OpenAI",
            )
        else:
            assert body["messages"][-2]["reasoning_content"] == "private reasoning"
        return _chat_reply(
            {"role": "assistant", "content": "Done"}, finish_reason="stop"
        )

    _mock_provider(monkeypatch, handler)
    target = _provider({"type": provider_type})
    async with open_assistant_model(None, target, model_name) as session:
        history = _chat_history()
        settings = assistant_model_settings(session)
        response = await session.model.request(
            history, settings, _tool_request_params()
        )
        if protocol != "gemini":
            assert any(isinstance(part, ThinkingPart) for part in response.parts)
        (call,) = response.tool_calls
        history += [
            response,
            ModelRequest(
                parts=[ToolReturnPart(call.tool_name, {"count": 1}, call.tool_call_id)]
            ),
        ]
        final = await session.model.request(history, settings, _tool_request_params())
    assert final.text == "Done"
    assert len(requests) == 2


class _Owner:
    def __init__(self, app):
        self.app = app
        self.api = None

    def _platform_api(self, deployment, *, stream):
        async def app(scope, receive, send):
            scope["state"] = {"assistant_deployment_id": deployment.model_id}
            await self.app(scope, receive, send)

        transport = StreamingASGITransport if stream else httpx.ASGITransport
        self.api = httpx.AsyncClient(
            base_url="http://assistant.internal",
            transport=transport(app=app),
            headers={
                "cookie": "session=platform",
                "authorization": "Bearer platform",
                "x-organization-id": "42",
            },
        )
        return self.api


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_probe_only_rejects_visible_tool_markup(monkeypatch, hidden):
    reply = _chat_reply().json()
    markup = "<tool_call>private</tool_call>"
    reply["choices"][0]["message"]["content"] = (
        f"<think>{markup}</think>" if hidden else markup
    )
    _mock_provider(monkeypatch, lambda _: httpx2.Response(200, json=reply))
    target = _provider({"type": "openai"})
    if hidden:
        await probe_model(None, target, "gpt-5.4")
    else:
        with pytest.raises(ServiceUnavailableException) as exc:
            await probe_model(None, target, "gpt-5.4")
        assert "incomplete tool" in exc.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("send_body", [False, True])
async def test_local_stream_rejects_missing_asgi_response_start(send_body):
    async def app(scope, receive, send):
        await receive()
        if send_body:
            await send({"type": "http.response.body", "body": b"unexpected"})
            await asyncio.Future()

    async with (
        httpx.AsyncClient(transport=StreamingASGITransport(app=app)) as api,
        asyncio.timeout(1),
    ):
        with pytest.raises(httpx.RemoteProtocolError, match="http.response.start"):
            await api.post("http://assistant.test/v1/chat/completions")


@pytest.mark.asyncio
async def test_local_stream_reads_incrementally_and_cancels_asgi(monkeypatch):
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "Authorization: Bearer wrong\nCookie: wrong"
    )
    closed = asyncio.Event()
    release = asyncio.Event()

    async def app(scope, receive, send):
        assert scope["path"] == "/v1/chat/completions"
        assert scope["state"]["assistant_deployment_id"] == 5
        headers = dict(scope["headers"])
        assert headers[b"authorization"] == b"Bearer platform"
        assert headers[b"cookie"] == b"session=platform"
        assert headers[b"x-organization-id"] == b"42"
        body = json.loads((await receive())["body"])
        assert body["temperature"] == 0
        assert body["max_tokens"] == 2048
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["stream"] is True
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        try:
            payload = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}
                ],
            }
            await send(
                {
                    "type": "http.response.body",
                    "body": f"data: {json.dumps(payload)}\n\n".encode(),
                    "more_body": True,
                }
            )
            await release.wait()
        finally:
            closed.set()

    owner = _Owner(app)
    target = AssistantDeployment(source="deployment", model_id=5, model="qwen3")
    async with (
        asyncio.timeout(3),
        open_assistant_model(owner, target, "qwen3", stream=True) as session,
    ):
        async with session.model.request_stream(
            _chat_history(),
            assistant_model_settings(session, mode="troubleshoot"),
            _tool_request_params(),
        ) as response:
            async for _ in response:
                assert response.get().text == "Hello"
                assert not closed.is_set()
                break
    assert closed.is_set()
    assert owner.api.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, exc_cls, message",
    [
        ("context", ServiceUnavailableException, "context limit"),
        ("http", ServiceUnavailableException, "Upstream HTTP 503"),
        ("timeout", GatewayTimeoutException, "timed out"),
        ("read", ServiceUnavailableException, "failed or was interrupted"),
    ],
)
async def test_model_errors_are_safe(monkeypatch, caplog, kind, exc_cls, message):
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        if kind == "timeout":
            raise httpx2.ReadTimeout("private diagnostics")
        if kind == "read":
            raise httpx2.ReadError("private diagnostics")
        if kind == "context":
            return httpx2.Response(
                400,
                json={
                    "error": {"message": "private diagnostics", "param": "input_tokens"}
                },
            )
        return httpx2.Response(503, json={"error": {"message": "private diagnostics"}})

    client = _mock_provider(monkeypatch, handler)
    with pytest.raises(exc_cls) as exc:
        async with open_assistant_model(
            None, _provider({"type": "openai"}), "gpt-5.4", stream=True
        ) as session:
            await session.model.request(
                _chat_history(),
                assistant_model_settings(session),
                _tool_request_params(),
            )
    assert message in exc.value.message
    assert "private diagnostics" not in exc.value.message
    assert "private diagnostics" not in caplog.text
    assert exc.value.__cause__ is None
    assert client.is_closed


@pytest.mark.asyncio
async def test_provider_cancellation_is_propagated(monkeypatch):
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def handler(request):
        assert request.url.path == "/v1/chat/completions"
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    client = _mock_provider(monkeypatch, handler)
    task = asyncio.create_task(
        probe_model(None, _provider({"type": "openai"}), "gpt-5.4")
    )
    async with asyncio.timeout(3):
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stopped.is_set()
    assert client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_dashscope_only_retries_thinking_rejection(monkeypatch, stream):
    requests = []

    async def send(self, request):
        body = json.loads(await request.aread())
        requests.append(body)
        assert request.url.path == "/compatible-mode/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        if len(requests) == 1:
            return httpx2.Response(
                400, json={"error": {"message": "enable_thinking required"}}
            )
        if stream:
            chunk = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Answer"},
                        "finish_reason": "stop",
                    }
                ],
            }
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            )
        return _chat_reply()

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    target = _provider({"type": "qwen", "qwenDomain": "workspace.test"})
    async with open_assistant_model(None, target, "qwen3", stream=stream) as session:
        args = (
            _chat_history(),
            assistant_model_settings(session),
            _tool_request_params(),
        )
        if stream:
            async with session.model.request_stream(*args) as response:
                async for _ in response:
                    pass
            assert response.get().text == "Answer"
        else:
            await session.model.request(*args)
    assert len(requests) == 2
    assert "enable_thinking" not in requests[0]
    assert requests[1] == {**requests[0], "enable_thinking": True}
