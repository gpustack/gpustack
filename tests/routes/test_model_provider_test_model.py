"""The provider-model ping: when a retry is worth a second request.

A thinking-only Qwen model rejects the parameterless ping with a 400 naming
``enable_thinking``; the test retries once with it set to True. Every other
failure means the same thing on a retry, so it is reported as-is after one
request.
"""

import json
from typing import Callable, Dict, List

import httpx
import pytest

from gpustack.routes import model_provider as route_module
from gpustack.schemas.model_provider import (
    ModelProviderTypeEnum,
    OpenAIConfig,
    QwenConfig,
    get_openai_output_token_limit,
    TestProviderModelInput,
)


def _stub_upstream(monkeypatch, respond: Callable[[httpx.Request], httpx.Response]):
    """Answer test-model from a stub, returning the JSON bodies it was sent.

    The route builds its own client, so the client is what gets replaced; the
    recorded bodies are the assertion that matters -- how many requests went
    out and which parameters each carried.
    """
    asked: List[Dict] = []
    real_client = httpx.AsyncClient

    def factory(*, base_url, **_kwargs):
        def record(request: httpx.Request) -> httpx.Response:
            asked.append(
                {"path": request.url.path, "json": json.loads(request.content)}
            )
            return respond(request)

        return real_client(transport=httpx.MockTransport(record), base_url=base_url)

    monkeypatch.setattr(route_module.httpx, "AsyncClient", factory)
    return asked


def _test_model(config, model_name="qwen3.7-max"):
    return route_module.try_model_with_provider(
        TestProviderModelInput(
            api_token="sk-test", config=config, model_name=model_name
        )
    )


def _qwen() -> QwenConfig:
    return QwenConfig(type=ModelProviderTypeEnum.QWEN, qwenEnableCompatible=True)


def _thinking_restricted() -> httpx.Response:
    return httpx.Response(
        400,
        json={
            "error": {
                "message": (
                    "<400> InternalError.Algo.InvalidParameter: The value of the "
                    "enable_thinking parameter is restricted to True."
                ),
                "type": "invalid_request_error",
            }
        },
    )


def _ok() -> httpx.Response:
    return httpx.Response(200, json={"choices": []})


class TestModelOutputTokenParameter:
    @pytest.mark.parametrize(
        ("model_name", "expected"),
        [
            ("gpt-5", {"max_completion_tokens": 16}),
            ("gpt-6.2-sol", {"max_completion_tokens": 16}),
            ("gpt-6.1-terra", {"max_completion_tokens": 16}),
            ("gpt-6-luna", {"max_completion_tokens": 16}),
            ("openai/gpt-6.2-sol", {"max_completion_tokens": 16}),
            ("GPT-6-LUNA", {"max_completion_tokens": 16}),
            ("openai/gpt-7-mini", {"max_completion_tokens": 16}),
            ("gpt-10", {"max_completion_tokens": 16}),
            ("o1-mini", {"max_completion_tokens": 16}),
            ("o3", {"max_completion_tokens": 16}),
            ("o4", {"max_completion_tokens": 16}),
            ("o5", {"max_completion_tokens": 16}),
            ("gpt-4o", {"max_tokens": 16}),
            ("gpt-4.1", {"max_tokens": 16}),
            ("gpt-3.5-turbo", {"max_tokens": 16}),
            ("gpt-oss-120b", {"max_tokens": 16}),
        ],
    )
    def test_model_family_selects_output_token_parameter(self, model_name, expected):
        config = OpenAIConfig(
            type="openai", openaiCustomUrl="https://compatible.invalid/v1"
        )
        assert get_openai_output_token_limit(config, model_name, 16) == expected

    @pytest.mark.asyncio
    async def test_gpt_6_request_sends_max_completion_tokens(self, monkeypatch):
        asked = _stub_upstream(monkeypatch, lambda _request: _ok())

        result = await _test_model(
            OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
            model_name="gpt-6.2-sol",
        )

        assert result.accessible is True
        assert asked[0]["json"]["max_completion_tokens"] == 16
        assert "max_tokens" not in asked[0]["json"]


class TestThinkingRestrictedRetry:
    @pytest.mark.asyncio
    async def test_a_thinking_restricted_rejection_is_retried_with_it_true(
        self, monkeypatch
    ):
        def respond(request: httpx.Request) -> httpx.Response:
            if "enable_thinking" in json.loads(request.content):
                return _ok()
            return _thinking_restricted()

        asked = _stub_upstream(monkeypatch, respond)

        result = await _test_model(_qwen())

        assert result.accessible is True
        assert len(asked) == 2
        assert "enable_thinking" not in asked[0]["json"]
        assert asked[1]["json"]["enable_thinking"] is True

    @pytest.mark.asyncio
    async def test_the_retry_failing_reports_the_first_error(self, monkeypatch):
        asked = _stub_upstream(monkeypatch, lambda _request: _thinking_restricted())

        result = await _test_model(_qwen())

        assert result.accessible is False
        assert len(asked) == 2
        assert "enable_thinking parameter is restricted to True" in (
            result.error_message or ""
        )

    @pytest.mark.asyncio
    async def test_a_first_attempt_success_costs_one_request(self, monkeypatch):
        asked = _stub_upstream(monkeypatch, lambda _request: _ok())

        result = await _test_model(_qwen())

        assert result.accessible is True
        assert len(asked) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status,text",
        [
            (401, '{"error":{"message":"invalid api key"}}'),
            (400, '{"error":{"message":"insufficient balance"}}'),
        ],
    )
    async def test_other_failures_are_not_retried(self, monkeypatch, status, text):
        asked = _stub_upstream(
            monkeypatch, lambda _request: httpx.Response(status, text=text)
        )

        result = await _test_model(_qwen())

        assert result.accessible is False
        assert len(asked) == 1

    @pytest.mark.asyncio
    async def test_non_qwen_providers_never_send_enable_thinking(self, monkeypatch):
        def respond(request: httpx.Request) -> httpx.Response:
            if "enable_thinking" in json.loads(request.content):
                return httpx.Response(400, text="unknown parameter")
            return _ok()

        asked = _stub_upstream(monkeypatch, respond)

        result = await _test_model(OpenAIConfig(type=ModelProviderTypeEnum.OPENAI))

        assert result.accessible is True
        assert asked[0]["json"].get("enable_thinking") is None


class TestProviderChatCompletionPaths:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "custom_url,token_field",
        [
            (None, "max_completion_tokens"),
            ("https://api.openai.com/v1", "max_completion_tokens"),
            ("https://openai-compatible.invalid/v1", "max_completion_tokens"),
        ],
    )
    async def test_openai_probe_sends_the_endpoint_token_limit(
        self, monkeypatch, custom_url, token_field
    ):
        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if body.get(token_field) == 16:
                return _ok()
            return httpx.Response(
                400,
                json={
                    "error": {"code": "unsupported_parameter", "param": "max_tokens"}
                },
            )

        asked = _stub_upstream(monkeypatch, respond)
        config = OpenAIConfig(type="openai", openaiCustomUrl=custom_url)
        result = await _test_model(config, model_name="gpt-6.2-astra")

        assert result.accessible is True, result.error_message
        assert len(asked) == 1
        assert asked[0]["json"].keys() & {"max_tokens", "max_completion_tokens"} == {
            token_field
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider_type", "expected_path"),
        [
            (ModelProviderTypeEnum.GEMINI, "/v1beta/openai/chat/completions"),
            (ModelProviderTypeEnum.GITHUB, "/chat/completions"),
            (ModelProviderTypeEnum.GROQ, "/openai/v1/chat/completions"),
            (ModelProviderTypeEnum.OPENROUTER, "/api/v1/chat/completions"),
        ],
    )
    async def test_test_model_dials_provider_chat_uri(
        self, monkeypatch, provider_type, expected_path
    ):
        from pydantic import TypeAdapter
        from gpustack.schemas.model_provider import ProviderConfigType

        asked = _stub_upstream(monkeypatch, lambda _request: _ok())
        config = TypeAdapter(ProviderConfigType).validate_python(
            {"type": provider_type.value}
        )

        result = await _test_model(config, model_name="test-model")

        assert result.accessible is True
        assert [call["path"] for call in asked] == [expected_path]
        assert asked[0]["json"]["model"] == "test-model"
