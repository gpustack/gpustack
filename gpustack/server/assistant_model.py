"""Adapt provider SDKs and deployed inference to PydanticAI.

Model visibility and selection belong in assistant.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass

import httpx2
from anthropic import AnthropicError, AsyncAnthropic
from google import genai
from google.genai.errors import APIError as GoogleAPIError
from google.genai.types import (
    HarmBlockThreshold,
    HarmCategory,
    HttpOptions,
    HttpRetryOptions,
)
from openai import AsyncOpenAI, OpenAIError
from pydantic import ValidationError
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelRequestTimeout,
    ModelTimeoutError,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import ModelRequest, ToolCallPart, UserPromptPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from gpustack.api.exceptions import GatewayTimeoutException, ServiceUnavailableException
from gpustack.schemas.assistant import AssistantDeployment
from gpustack.schemas.model_provider import (
    BaseProviderConfig,
    GeminiConfig,
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
    get_openai_output_token_limit,
    requires_qwen_thinking,
)
from gpustack.server.assistant_stream import (
    PlatformModelTransport,
    VisibleText,
    upstream_error,
)
from gpustack.server.assistant_tools import _Resources, _TOOLS, _tool_schema
from gpustack.server.assistant_tools import (
    _use_local_qwen_template as use_local_qwen_template,
)

_CHAT_TIMEOUT = 300
_PROVIDER_OUTPUT_TOKENS = 4096
_SDK_PLACEHOLDER_KEY = "assistant"
_PROBE_ERROR = (
    "The model request failed with tools enabled. "
    "Check connectivity and tool calling support."
)
_SDK_HEADERS = {
    "accept",
    "accept-encoding",
    "anthropic-beta",
    "connection",
    "content-length",
    "content-type",
    "host",
    "user-agent",
}


@dataclass(frozen=True)
class AssistantModelSession:
    model: Model
    config: BaseProviderConfig | None


def assistant_model_settings(
    session: AssistantModelSession, *, mode: str = "auto"
) -> ModelSettings:
    """Translate assistant generation settings to the session model's protocol."""
    config = session.config
    local_qwen = use_local_qwen_template(session.model.model_name, config)
    settings = ModelSettings(max_tokens=_PROVIDER_OUTPUT_TOKENS)
    if config is None or local_qwen:
        settings["temperature"] = 0
        if mode == "troubleshoot":
            settings["max_tokens"] = 2048
    if local_qwen:
        settings["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if config is not None and config.type == ModelProviderTypeEnum.CLAUDE:
        settings["thinking"] = False
    if isinstance(config, GeminiConfig):
        settings.update(_gemini_settings(config))
    return settings


def _gemini_settings(config: GeminiConfig) -> GoogleModelSettings:
    settings = GoogleModelSettings()
    budget = config.geminiThinkingBudget
    if budget is not None:
        if not float(budget).is_integer() or budget < -1:
            raise ServiceUnavailableException(
                message="The Gemini thinking budget must be an integer of at least -1."
            )
        settings["google_thinking_config"] = {"thinking_budget": int(budget)}
    if config.geminiSafetySetting:
        try:
            settings["google_safety_settings"] = [
                {
                    "category": HarmCategory[category.upper()],
                    "threshold": HarmBlockThreshold[threshold.upper()],
                }
                for category, threshold in config.geminiSafetySetting.items()
            ]
        except KeyError:
            raise ServiceUnavailableException(
                message="The Gemini safety settings contain an invalid category or threshold."
            ) from None
    return settings


def _json_request(request: httpx2.Request, body: dict) -> httpx2.Request:
    headers = request.headers.copy()
    headers.pop("content-length", None)
    return httpx2.Request(
        request.method,
        request.url,
        headers=headers,
        json=body,
        extensions=request.extensions,
    )


class _OpenAITransport(httpx2.AsyncHTTPTransport):
    def __init__(self, *, proxy: str | None):
        super().__init__(proxy=proxy, trust_env=False)
        self.summary_disabled = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/v1/responses":
            return await super().handle_async_request(request)
        if self.summary_disabled:
            return await super().handle_async_request(self._without_summary(request))
        response = await super().handle_async_request(request)
        if response.status_code != 400:
            return response
        await response.aread()
        error = response.text.lower()
        if "reasoning" not in error or not ("summary" in error or "verified" in error):
            return response
        retry = self._without_summary(request)
        if retry is request:
            return response
        await response.aclose()
        self.summary_disabled = True
        return await super().handle_async_request(retry)

    @staticmethod
    def _without_summary(request: httpx2.Request) -> httpx2.Request:
        body = json.loads(request.content)
        reasoning = body.get("reasoning")
        if not reasoning or "summary" not in reasoning:
            return request
        del reasoning["summary"]
        if not reasoning:
            del body["reasoning"]
        return _json_request(request, body)


class _QwenTransport(httpx2.AsyncHTTPTransport):
    def __init__(self, *, proxy: str | None):
        super().__init__(proxy=proxy, trust_env=False)
        self.enable_thinking = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(await request.aread())
        if self.enable_thinking and "enable_thinking" not in body:
            request = self._thinking_request(request, body)
        response = await super().handle_async_request(request)
        if response.status_code != 400 or "enable_thinking" in body:
            return response
        await response.aread()
        if not requires_qwen_thinking(
            ModelProviderTypeEnum.QWEN, response.status_code, response.text
        ):
            return response
        await response.aclose()
        self.enable_thinking = True
        return await super().handle_async_request(self._thinking_request(request, body))

    @staticmethod
    def _thinking_request(request: httpx2.Request, body: dict) -> httpx2.Request:
        body["enable_thinking"] = True
        return _json_request(request, body)


def _provider_http_client(target: ModelProvider) -> httpx2.AsyncClient:
    if isinstance(target.config, OpenAIConfig) and target.config.is_official_api():
        return httpx2.AsyncClient(
            timeout=target.timeout,
            trust_env=False,
            transport=_OpenAITransport(proxy=target.proxy_url),
        )
    if target.config.type == ModelProviderTypeEnum.QWEN:
        return httpx2.AsyncClient(
            timeout=target.timeout,
            trust_env=False,
            transport=_QwenTransport(proxy=target.proxy_url),
        )
    return httpx2.AsyncClient(
        timeout=target.timeout, proxy=target.proxy_url, trust_env=False
    )


def _configure_headers(client: httpx2.AsyncClient, headers: dict[str, str]) -> None:
    async def apply_provider_headers(request: httpx2.Request) -> None:
        # The SDKs can read process-global API keys or custom headers even with
        # trust_env=False. Only the selected provider supplies credentials.
        for name in list(request.headers):
            if name not in _SDK_HEADERS:
                del request.headers[name]
        request.headers["host"] = request.url.netloc.decode("ascii")
        request.headers.update(headers)

    client.event_hooks["request"].append(apply_provider_headers)


def _openai_model(
    client: httpx2.AsyncClient,
    base_url: str,
    model_name: str,
    config: BaseProviderConfig | None,
) -> Model:
    sdk = AsyncOpenAI(
        base_url=base_url,
        api_key=_SDK_PLACEHOLDER_KEY,
        http_client=client,
        max_retries=0,
    )
    provider = OpenAIProvider(openai_client=sdk)
    if isinstance(config, OpenAIConfig) and config.is_official_api():
        name = model_name.lower()
        if name in ("gpt-5.6", "gpt-6") or name.startswith(
            ("gpt-5.6-", "gpt-6-", "gpt-6.")
        ):
            return OpenAIResponsesModel(
                model_name,
                provider=provider,
                profile=OpenAIModelProfile(
                    openai_supports_encrypted_reasoning_content=True
                ),
                settings={"openai_store": False, "openai_reasoning_summary": "auto"},
            )
        return OpenAIChatModel(
            model_name,
            provider=provider,
            profile=OpenAIModelProfile(
                openai_chat_streaming_requires_finish_reason=True
            ),
        )

    max_completion_tokens = config is not None and (
        config.type == ModelProviderTypeEnum.GROQ
        or (
            isinstance(config, OpenAIConfig)
            and "max_completion_tokens"
            in get_openai_output_token_limit(
                config, model_name, _PROVIDER_OUTPUT_TOKENS
            )
        )
    )
    profile = OpenAIModelProfile(
        # Assistant tools already define compact wire schemas, including open maps.
        json_schema_transformer=None,
        openai_chat_supports_max_completion_tokens=max_completion_tokens,
        openai_chat_streaming_requires_finish_reason=True,
        openai_supports_strict_tool_definition=False,
        openai_system_prompt_role="system",
    )
    if config is not None and config.type == ModelProviderTypeEnum.OPENROUTER:
        return OpenRouterModel(
            model_name, provider=OpenRouterProvider(openai_client=sdk), profile=profile
        )
    return OpenAIChatModel(model_name, provider=provider, profile=profile)


async def _provider_model(
    stack: AsyncExitStack, target: ModelProvider, model_name: str
) -> Model:
    config = target.config
    base_url, chat_path = config.get_chat_url()
    if not base_url or not chat_path:
        raise ValueError("Missing provider endpoint")
    api_token = target.api_tokens[0] if target.api_tokens else None
    client = await stack.enter_async_context(_provider_http_client(target))
    if isinstance(config, GeminiConfig):
        if not api_token:
            raise ServiceUnavailableException(message="The Gemini API key is missing.")
        _configure_headers(client, {"x-goog-api-key": api_token})
        sdk = genai.Client(
            vertexai=False,
            api_key=_SDK_PLACEHOLDER_KEY,
            http_options=HttpOptions(
                base_url=base_url,
                api_version=config.apiVersion or "v1beta",
                httpx_async_client=client,
                timeout=target.timeout * 1000,
                retry_options=HttpRetryOptions(attempts=1),
            ),
        )
        stack.callback(sdk.close)
        stack.push_async_callback(sdk.aio.aclose)
        return GoogleModel(model_name, provider=GoogleProvider(client=sdk))
    _configure_headers(client, config.get_chat_headers(api_token))
    if config.type == ModelProviderTypeEnum.CLAUDE:
        sdk = AsyncAnthropic(
            base_url=base_url + chat_path.removesuffix("/v1/messages"),
            api_key=_SDK_PLACEHOLDER_KEY,
            http_client=client,
            max_retries=0,
            default_headers=config.get_chat_headers(None),
        )
        return AnthropicModel(
            model_name, provider=AnthropicProvider(anthropic_client=sdk)
        )
    return _openai_model(
        client,
        base_url + chat_path.removesuffix("/chat/completions"),
        model_name,
        config,
    )


def _model_http_error(exc: ModelHTTPError, error: str, stream: bool):
    if not stream:
        return ServiceUnavailableException(
            message=f"{error} Upstream HTTP {exc.status_code}."
        )
    body = exc.body if isinstance(exc.body, dict) else {}
    fields = body.get("error", body)
    if isinstance(exc, ModelContextWindowExceededError):
        fields = {"code": "context_length_exceeded"}
    return upstream_error(None if exc.in_stream else exc.status_code, fields)


def _stream_protocol_error():
    return ServiceUnavailableException(
        message="The model returned an invalid or incomplete streaming response.",
        details={"code": "stream_protocol"},
    )


@contextmanager
def _model_client_errors(message: str):
    # Plain validation and timeout errors are ambiguous outside the SDK call.
    try:
        yield
    except ValueError:
        raise ServiceUnavailableException(message=message) from None
    except TimeoutError:
        raise GatewayTimeoutException(message="Assistant request timed out") from None


@asynccontextmanager
async def open_assistant_model(
    owner,
    target: AssistantDeployment | ModelProvider,
    model_name: str,
    *,
    stream: bool = False,
    error: str = "Assistant model request failed",
) -> AsyncIterator[AssistantModelSession]:
    """Open a request-scoped model using the route's validated target."""
    deadline = asyncio.timeout(_CHAT_TIMEOUT)
    try:
        async with deadline, AsyncExitStack() as stack:
            with _model_client_errors(error):
                if isinstance(target, AssistantDeployment):
                    api = await stack.enter_async_context(
                        owner._platform_api(target, stream=stream)
                    )
                    client = await stack.enter_async_context(
                        httpx2.AsyncClient(
                            transport=PlatformModelTransport(api), trust_env=False
                        )
                    )
                    model = _openai_model(
                        client, "http://assistant.internal/v1", model_name, None
                    )
                    session = AssistantModelSession(model, None)
                else:
                    model = await _provider_model(stack, target, model_name)
                    session = AssistantModelSession(model, target.config)
            yield session
    except TimeoutError:
        if not deadline.expired():
            raise
        raise GatewayTimeoutException(message="Assistant request timed out") from None
    except (
        httpx2.TimeoutException,
        ModelTimeoutError,
        ModelRequestTimeout,
    ):
        raise GatewayTimeoutException(message="Assistant request timed out") from None
    except ModelHTTPError as exc:
        raise _model_http_error(exc, error, stream) from None
    except (httpx2.TransportError, ModelConnectionError) as exc:
        if stream:
            # PydanticAI 2.79 reports clean EOF without the required Chat
            # Completions finish marker as a connection error without a cause.
            if (
                isinstance(exc, ModelConnectionError)
                and exc.phase == "read"
                and exc.__cause__ is None
                and exc.message == "Streamed response ended without a `finish_reason`"
            ):
                raise _stream_protocol_error() from None
            raise ServiceUnavailableException(
                message="The connection to the model failed or was interrupted.",
                details={"code": "stream_transport"},
            ) from None
        raise ServiceUnavailableException(message=error) from None
    except (ModelAPIError, UnexpectedModelBehavior) as exc:
        if stream:
            if isinstance(exc, ModelAPIError) and exc.in_stream:
                raise upstream_error(None) from None
            raise _stream_protocol_error() from None
        raise ServiceUnavailableException(message=error) from None
    except (
        httpx2.HTTPError,
        httpx2.InvalidURL,
        OpenAIError,
        AnthropicError,
        GoogleAPIError,
    ):
        raise ServiceUnavailableException(message=error) from None


async def test_assistant_model(
    owner, target: AssistantDeployment | ModelProvider, model_name: str
) -> None:
    """Check native tool calling without executing a platform tool."""
    async with open_assistant_model(
        owner, target, model_name, error=_PROBE_ERROR
    ) as session:
        settings = assistant_model_settings(session)
        if isinstance(session.model, OpenAIResponsesModel):
            settings["extra_body"] = {
                "tool_choice": {"type": "function", "name": "get_resources"}
            }
        with _model_client_errors(_PROBE_ERROR):
            reply = await session.model.request(
                [
                    ModelRequest(
                        parts=[
                            UserPromptPart("Call get_resources now with no arguments.")
                        ]
                    )
                ],
                settings,
                ModelRequestParameters(
                    function_tools=[
                        ToolDefinition(
                            name="get_resources",
                            description=_TOOLS["get_resources"][0],
                            parameters_json_schema=_tool_schema(_Resources),
                            strict=False,
                        )
                    ],
                ),
            )
        visible = await VisibleText.parse(reply.text or "")
        if (
            reply.finish_reason in ("length", "error", "content_filter")
            or visible.markup
        ):
            raise ServiceUnavailableException(
                message="The model returned an incomplete tool response."
            )
        for call in reply.parts:
            if not isinstance(call, ToolCallPart) or not call.tool_call_id:
                continue
            if call.tool_name != "get_resources":
                continue
            try:
                _Resources.model_validate_json(call.args_as_json_str())
            except ValidationError:
                continue
            return
    raise ServiceUnavailableException(
        message=(
            "The model did not return a valid tool call. "
            "Enable automatic tool calling and retry."
        )
    )
