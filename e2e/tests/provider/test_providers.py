"""Cloud model provider tests, organized by provider.

- TestDoubaoProvider / TestQwenProvider / TestOpenAIProvider: create the
  provider, route to one of its models and verify chat inference through
  the route. TestOpenAIProvider additionally covers a route whose only
  target is the provider target, and the provider connection test API.

Creating a provider is a subset of the access scenario, so each provider
has a single end-to-end case rather than separate create/access cases.

A provider class is skipped unless the provider is enabled and has an API
key in the providers section of config.yaml. Provider resources created
here are registered for cleanup, so they are removed after each test.
"""

import json
import logging
import time

import allure
import pytest

from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig, ProviderConfig

logger = logging.getLogger(__name__)

CHAT_COMPLETION_MAX_RETRIES = 10
CHAT_COMPLETION_RETRY_INTERVAL = 1


def _skip_unless_enabled(provider_cfg: ProviderConfig, provider_name: str) -> None:
    """Skip the test when the provider is not configured."""
    if not provider_cfg.enabled:
        pytest.skip(f"{provider_name} provider not enabled")
    if not provider_cfg.api_key:
        pytest.skip(f"{provider_name} API key not configured")


def _provider_config(provider_cfg: ProviderConfig, provider_type: str) -> dict:
    """Provider config payload, including a custom endpoint when set."""
    config = {"type": provider_type}
    if provider_cfg.endpoint:
        config["openaiCustomUrl"] = provider_cfg.endpoint
    return config


def _create_provider(
    gpustack_client: GPUStackClient,
    provider_cfg: ProviderConfig,
    provider_type: str,
    model_name: str,
    name: str,
    cleanup_providers,
) -> dict:
    """Create a model provider and register it for cleanup."""
    with allure.step(f"Create {provider_type} provider {name}"):
        provider = gpustack_client.create_model_provider(
            name=name,
            config=_provider_config(provider_cfg, provider_type),
            api_tokens=[{"input": provider_cfg.api_key}],
            models=[{"name": model_name, "category": "llm"}],
        )
        cleanup_providers.append(provider["id"])
        logger.info(
            f"Provider {name} created with ID: {provider['id']}, "
            f"type={provider_type}, model={model_name}"
        )
        allure.attach(
            json.dumps(provider, indent=2, ensure_ascii=False),
            name="Created provider",
            attachment_type=allure.attachment_type.JSON,
        )
        assert provider["id"] > 0
        assert provider["name"] == name
    return provider


def _create_route(
    gpustack_client: GPUStackClient,
    provider: dict,
    model_name: str,
    name: str,
    cleanup_routes,
) -> dict:
    """Create a model route targeting the provider's model."""
    with allure.step(f"Create route {name} to {model_name}"):
        route = gpustack_client.create_model_route(
            name=name,
            categories=["llm"],
            targets=[
                {
                    "provider_id": provider["id"],
                    "provider_model_name": model_name,
                    "weight": 100,
                }
            ],
        )
        cleanup_routes.append(route["id"])
        logger.info(f"Route {name} created with ID: {route['id']}")
        allure.attach(
            json.dumps(route, indent=2, ensure_ascii=False),
            name="Created route",
            attachment_type=allure.attachment_type.JSON,
        )
    return route


def _verify_chat_inference(gpustack_client: GPUStackClient, route_name: str) -> None:
    """Verify chat completion through the route returns non-empty content.

    Retries on 503 while the route becomes ready.
    """
    with allure.step(f"Run chat completion via route {route_name}"):
        response = None
        last_error = None
        for attempt in range(CHAT_COMPLETION_MAX_RETRIES):
            try:
                response = gpustack_client.chat_completion(
                    model=route_name,
                    messages=[{"role": "user", "content": "Hello"}],
                    max_tokens=50,
                )
                break
            except GPUStackClientError as e:
                if e.status_code != 503:
                    raise
                logger.info(
                    f"Route {route_name} not ready (attempt "
                    f"{attempt + 1}/{CHAT_COMPLETION_MAX_RETRIES}), retrying"
                )
                last_error = e
                time.sleep(CHAT_COMPLETION_RETRY_INTERVAL)
        if response is None:
            raise last_error

        content = response["choices"][0]["message"]["content"]
        logger.info(f"Chat completion via {route_name} returned: {content!r}")
        allure.attach(
            json.dumps(response, indent=2, ensure_ascii=False),
            name="Chat completion response",
            attachment_type=allure.attachment_type.JSON,
        )
        assert content, "Empty chat completion content"


@allure.story("Doubao Provider")
@pytest.mark.provider
class TestDoubaoProvider:
    """Doubao provider tests."""

    @allure.title("Create Doubao provider and verify model access")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_provider_and_model_access(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        cleanup_providers,
        cleanup_routes,
    ):
        provider_cfg = e2e_config.providers.doubao
        _skip_unless_enabled(provider_cfg, "Doubao")

        model_name = "doubao-pro-32k"
        provider = _create_provider(
            gpustack_client,
            provider_cfg,
            provider_type="doubao",
            model_name=model_name,
            name="e2e-test-doubao",
            cleanup_providers=cleanup_providers,
        )
        route = _create_route(
            gpustack_client,
            provider,
            model_name=model_name,
            name="e2e-test-doubao-route",
            cleanup_routes=cleanup_routes,
        )
        _verify_chat_inference(gpustack_client, route["name"])


@allure.story("Qwen Provider")
@pytest.mark.provider
class TestQwenProvider:
    """Qwen provider tests."""

    @allure.title("Create Qwen provider and verify model access")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_provider_and_model_access(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        cleanup_providers,
        cleanup_routes,
    ):
        provider_cfg = e2e_config.providers.qwen
        _skip_unless_enabled(provider_cfg, "Qwen")

        model_name = "qwen-turbo"
        provider = _create_provider(
            gpustack_client,
            provider_cfg,
            provider_type="qwen",
            model_name=model_name,
            name="e2e-test-qwen",
            cleanup_providers=cleanup_providers,
        )
        route = _create_route(
            gpustack_client,
            provider,
            model_name=model_name,
            name="e2e-test-qwen-route",
            cleanup_routes=cleanup_routes,
        )
        _verify_chat_inference(gpustack_client, route["name"])


@allure.story("OpenAI Provider")
@pytest.mark.provider
class TestOpenAIProvider:
    """OpenAI provider tests."""

    @allure.title("Create OpenAI provider and verify model access")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_provider_and_model_access(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        cleanup_providers,
        cleanup_routes,
    ):
        provider_cfg = e2e_config.providers.openai
        _skip_unless_enabled(provider_cfg, "OpenAI")

        model_name = "gpt-4o-mini"
        provider = _create_provider(
            gpustack_client,
            provider_cfg,
            provider_type="openai",
            model_name=model_name,
            name="e2e-test-openai",
            cleanup_providers=cleanup_providers,
        )
        route = _create_route(
            gpustack_client,
            provider,
            model_name=model_name,
            name="e2e-test-openai-route",
            cleanup_routes=cleanup_routes,
        )
        _verify_chat_inference(gpustack_client, route["name"])

    @allure.title("Provider-only Route serves through the provider target")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_provider_only_route_serving(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        cleanup_providers,
        cleanup_routes,
    ):
        provider_cfg = e2e_config.providers.openai
        _skip_unless_enabled(provider_cfg, "OpenAI")

        model_name = "gpt-4o-mini"
        provider = _create_provider(
            gpustack_client,
            provider_cfg,
            provider_type="openai",
            model_name=model_name,
            name="e2e-test-openai-only-provider",
            cleanup_providers=cleanup_providers,
        )
        route = _create_route(
            gpustack_client,
            provider,
            model_name=model_name,
            name="e2e-test-openai-only-route",
            cleanup_routes=cleanup_routes,
        )
        _verify_chat_inference(gpustack_client, route["name"])

    @allure.title("Test OpenAI provider connection")
    @allure.severity(allure.severity_level.NORMAL)
    def test_connection(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
    ):
        provider_cfg = e2e_config.providers.openai
        _skip_unless_enabled(provider_cfg, "OpenAI")

        with allure.step("Test connection to OpenAI model gpt-4o-mini"):
            result = gpustack_client.test_provider_model(
                config=_provider_config(provider_cfg, "openai"),
                model_name="gpt-4o-mini",
                api_token=provider_cfg.api_key,
            )
            logger.info(f"OpenAI connection test result: {result}")
            allure.attach(
                json.dumps(result, indent=2, ensure_ascii=False),
                name="Connection test result",
                attachment_type=allure.attachment_type.JSON,
            )
            assert result is not None


@pytest.mark.provider
class TestTokenlessProvider:
    """Provider CRUD without API tokens (ref #6855).

    Providers fronting an unauthenticated endpoint are created without
    api_tokens; the CRUD paths must not 500. A PUT that omits api_tokens
    leaves the stored tokens alone — only an explicit empty list clears
    them, and a non-empty list replaces.
    """

    @allure.title("Tokenless provider CRUD keeps token update semantics")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_tokenless_provider_crud_and_token_semantics(
        self,
        gpustack_client: GPUStackClient,
        cleanup_providers,
    ):
        name = "e2e-tokenless-provider"

        with allure.step("Create a provider without api_tokens"):
            provider = gpustack_client.create_model_provider(
                name=name,
                config={"type": "openai"},
                models=[{"name": "tokenless-model", "category": "llm"}],
            )
            cleanup_providers.append(provider["id"])
            assert provider["id"] > 0
            assert provider["name"] == name

        with allure.step("Tokenless provider is readable and listable"):
            detail = gpustack_client.get_model_provider(provider["id"])
            assert detail["name"] == name
            items = gpustack_client.list_model_providers().get("items", [])
            assert any(
                item["id"] == provider["id"] for item in items
            ), "Tokenless provider missing from the provider list"

        def _stored_token_count() -> int:
            current = gpustack_client.get_model_provider(provider["id"])
            return len(current.get("api_tokens") or [])

        with allure.step("PUT omitting api_tokens keeps stored tokens"):
            gpustack_client.update_model_provider(
                provider["id"], name=name, description="touch without tokens"
            )
            assert (
                _stored_token_count() == 0
            ), "Tokenless provider created with tokens it was not given"

        with allure.step("PUT with a token stores it"):
            gpustack_client.update_model_provider(
                provider["id"],
                name=name,
                api_tokens=[{"input": "e2e-tokenless-token-a"}],
            )
            assert _stored_token_count() == 1

        with allure.step("PUT omitting api_tokens does not clear stored tokens"):
            gpustack_client.update_model_provider(
                provider["id"], name=name, description="second touch"
            )
            assert (
                _stored_token_count() == 1
            ), "PUT without api_tokens cleared the stored token"

        with allure.step("PUT with an empty list clears stored tokens"):
            gpustack_client.update_model_provider(
                provider["id"], name=name, api_tokens=[]
            )
            assert _stored_token_count() == 0

        with allure.step("PUT with a new token replaces"):
            gpustack_client.update_model_provider(
                provider["id"],
                name=name,
                api_tokens=[{"input": "e2e-tokenless-token-b"}],
            )
            assert _stored_token_count() == 1
