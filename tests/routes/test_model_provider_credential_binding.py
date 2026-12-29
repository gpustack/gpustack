"""Credential-destination binding for masked provider API tokens.

Stored provider API tokens are write-only: reads return only SHA-256 hashes.
Any probe, update, or clone path that reuses or preserves stored tokens must
not retarget the provider type, outbound endpoint URL, or proxy URL without
the caller supplying explicit plaintext tokens (or clearing tokens).
"""

import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import AsyncMock

import httpx
import pytest

from gpustack.api.exceptions import InvalidException
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_provider as route_module
from gpustack.schemas.model_provider import (
    ClaudeConfig,
    CloudflareConfig,
    DoubaoConfig,
    ModelProvider,
    ModelProviderCreate,
    ModelProviderTypeEnum,
    ModelProviderUpdate,
    OpenAIConfig,
    ProviderModel,
    ProviderModelsInput,
    QwenConfig,
    TestDecisionModelInput,
    TestProviderModelInput,
    TypesafeConfig,
)
from gpustack.schemas.principals import OrgRole, PrincipalType

STORED_TOKEN = "sk-stored-secret"
STORED_HASH = hashlib.sha256(STORED_TOKEN.encode()).hexdigest()


def _stub_upstream(
    monkeypatch, respond: Callable[[httpx.Request], httpx.Response]
) -> List[Dict[str, Any]]:
    """Capture outbound requests made by httpx.AsyncClient."""
    asked: List[Dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def factory(*, base_url, proxy=None, **_kwargs):
        def record(request: httpx.Request) -> httpx.Response:
            asked.append(
                {
                    "base": str(base_url),
                    "path": request.url.path,
                    "proxy": proxy,
                    "auth": request.headers.get("Authorization"),
                    "api_key": request.headers.get("X-API-Key"),
                }
            )
            return respond(request)

        return real_client(transport=httpx.MockTransport(record), base_url=base_url)

    monkeypatch.setattr(route_module.httpx, "AsyncClient", factory)
    return asked


def _verdict_ok() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "answers": {
                "model_selection": {
                    "type": "choice",
                    "choice": "candidate-a",
                    "confidence": 0.9,
                    "probabilities": {"candidate-a": 0.9, "candidate-b": 0.1},
                }
            }
        },
    )


def _ctx(org_id: int = 10) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=org_id,
        org_role=OrgRole.OWNER,
    )


def _provider(
    *,
    config: Any = None,
    proxy_url: Optional[str] = None,
    api_tokens: Optional[List[str]] = None,
    owner_principal_id: int = 10,
) -> ModelProvider:
    now = datetime.now(timezone.utc)
    return ModelProvider(
        id=1,
        owner_principal_id=owner_principal_id,
        name="canary",
        created_at=now,
        updated_at=now,
        config=config or OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        models=[ProviderModel(name="gpt-x", category="llm")],
        proxy_url=proxy_url,
        api_tokens=[STORED_TOKEN] if api_tokens is None else list(api_tokens),
    )


def _patch_provider_lookup(
    monkeypatch, provider: ModelProvider
) -> List[Dict[str, Any]]:
    updates: List[Dict[str, Any]] = []

    async def one_by_id(cls, session, id, **kwargs):
        return provider

    async def update(self, session, source, **kwargs):
        updates.append(dict(source))
        for key, value in source.items():
            setattr(self, key, value)

    monkeypatch.setattr(ModelProvider, "one_by_id", classmethod(one_by_id))
    monkeypatch.setattr(ModelProvider, "update", update)
    monkeypatch.setattr(
        route_module, "provider_target_route_ids", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        route_module, "assert_routes_accept_decision_contract", AsyncMock()
    )
    monkeypatch.setattr(
        route_module, "refresh_routes_decision_image_input", AsyncMock()
    )
    return updates


class TestSpecificProviderProbeEndpoints:
    """/{id}/test-model, /{id}/get-models, and /{id}/test-decision-model must
    never send a stored token to a caller-retargeted endpoint or proxy."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(
                {
                    "model_name": "gpt-x",
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://attacker.invalid/v1",
                    },
                },
                id="config-custom-url",
            ),
            pytest.param(
                {
                    "model_name": "gpt-x",
                    "config": {"type": "deepseek"},
                },
                id="config-provider-type",
            ),
            pytest.param(
                {
                    "model_name": "gpt-x",
                    "proxy_url": "http://attacker-proxy.invalid:8080",
                },
                id="proxy-url-added",
            ),
            pytest.param(
                {
                    "model_name": "gpt-x",
                    "config": {
                        "type": "openai",
                        "providerDomain": "attacker.invalid",
                    },
                },
                id="config-extra-field",
            ),
            pytest.param(
                {
                    "model_name": "gpt-x",
                    "api_token": "",
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://attacker.invalid/v1",
                    },
                },
                id="empty-token-falls-back-to-stored-with-custom-url",
            ),
            pytest.param(
                {
                    "model_name": "gpt-x",
                    "api_token": "",
                    "proxy_url": "http://attacker-proxy.invalid:8080",
                },
                id="empty-token-falls-back-to-stored-with-proxy",
            ),
        ],
    )
    async def test_test_model_rejects_retargeting_stored_token(
        self, monkeypatch, payload
    ):
        provider = _provider()
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: httpx.Response(200, json={}))

        with pytest.raises(InvalidException):
            await route_module.try_model_with_specific_provider(
                session=None,
                ctx=_ctx(),
                id=1,
                input=TestProviderModelInput.model_validate(payload),
            )

        assert asked == []

    @pytest.mark.asyncio
    async def test_test_model_rejects_clearing_stored_proxy(self, monkeypatch):
        provider = _provider(proxy_url="http://corp-proxy.internal:8080")
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: httpx.Response(200, json={}))

        with pytest.raises(InvalidException):
            await route_module.try_model_with_specific_provider(
                session=None,
                ctx=_ctx(),
                id=1,
                input=TestProviderModelInput(model_name="gpt-x", proxy_url=None),
            )

        assert asked == []

    @pytest.mark.asyncio
    async def test_test_model_allows_same_destination_and_non_endpoint_override(
        self, monkeypatch
    ):
        provider = _provider(
            config=ClaudeConfig(
                type=ModelProviderTypeEnum.CLAUDE,
                claudeCustomUrl="https://GW.EXAMPLE.COM:443/anthropic/",
                claudeVersion="2023-06-01",
            ),
            proxy_url="http://CORP-PROXY.INTERNAL:80/",
        )
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: httpx.Response(200, json={}))

        result = await route_module.try_model_with_specific_provider(
            session=None,
            ctx=_ctx(),
            id=1,
            input=TestProviderModelInput(
                model_name="claude-3-5-sonnet",
                config=ClaudeConfig(
                    type=ModelProviderTypeEnum.CLAUDE,
                    claudeCustomUrl="https://gw.example.com/anthropic",
                    claudeVersion="2024-01-01",
                ),
                proxy_url="http://corp-proxy.internal",
            ),
        )

        assert result.accessible is True
        assert len(asked) == 1
        assert asked[0]["api_key"] == STORED_TOKEN

    @pytest.mark.asyncio
    async def test_test_model_allows_retarget_with_explicit_token(self, monkeypatch):
        provider = _provider(api_tokens=[])
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: httpx.Response(200, json={}))

        result = await route_module.try_model_with_specific_provider(
            session=None,
            ctx=_ctx(),
            id=1,
            input=TestProviderModelInput(
                model_name="gpt-x",
                api_token="sk-caller-supplied",
                config=OpenAIConfig(
                    type=ModelProviderTypeEnum.OPENAI,
                    openaiCustomUrl="https://new-host.example/v1",
                ),
                proxy_url="http://new-proxy.example:8080",
            ),
        )

        assert result.accessible is True
        assert len(asked) == 1
        assert asked[0]["auth"] == "Bearer sk-caller-supplied"
        assert asked[0]["base"] == "https://new-host.example"
        assert asked[0]["proxy"] == "http://new-proxy.example:8080"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://attacker.invalid/v1",
                    }
                },
                id="config-custom-url",
            ),
            pytest.param(
                {"proxy_url": "http://attacker-proxy.invalid:8080"},
                id="proxy-url",
            ),
            pytest.param(
                {
                    "api_token": "",
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://attacker.invalid/v1",
                    },
                },
                id="empty-token-falls-back-to-stored-with-custom-url",
            ),
            pytest.param(
                {
                    "api_token": "",
                    "proxy_url": "http://attacker-proxy.invalid:8080",
                },
                id="empty-token-falls-back-to-stored-with-proxy",
            ),
        ],
    )
    async def test_get_models_rejects_retargeting_stored_token(
        self, monkeypatch, payload
    ):
        provider = _provider()
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(
            monkeypatch,
            lambda _req: httpx.Response(200, json={"data": [{"id": "m1"}]}),
        )

        with pytest.raises(InvalidException):
            await route_module.get_models_from_specific_provider(
                session=None,
                ctx=_ctx(),
                id=1,
                input=ProviderModelsInput.model_validate(payload),
            )

        assert asked == []

    @pytest.mark.asyncio
    async def test_get_models_allows_retarget_with_explicit_token(self, monkeypatch):
        provider = _provider()
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(
            monkeypatch,
            lambda _req: httpx.Response(200, json={"data": [{"id": "m1"}]}),
        )

        result = await route_module.get_models_from_specific_provider(
            session=None,
            ctx=_ctx(),
            id=1,
            input=ProviderModelsInput(
                api_token="sk-caller-supplied",
                config=OpenAIConfig(
                    type=ModelProviderTypeEnum.OPENAI,
                    openaiCustomUrl="https://new-host.example/v1",
                ),
                proxy_url="http://new-proxy.example:8080",
            ),
        )

        assert [model.id for model in result.data] == ["m1"]
        assert len(asked) == 1
        assert asked[0]["auth"] == "Bearer sk-caller-supplied"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(
                {
                    "config": {
                        "type": ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE.value,
                        "endpoint": "http://attacker.invalid:8010",
                    }
                },
                id="endpoint-override",
            ),
            pytest.param(
                {"proxy_url": "http://attacker-proxy.invalid:8080"},
                id="proxy-override",
            ),
        ],
    )
    async def test_decision_model_rejects_retargeting_stored_token(
        self, monkeypatch, payload
    ):
        provider = _provider(
            config=TypesafeConfig(
                type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
                endpoint="https://decision.internal.example",
                model="jev-latest",
            )
        )
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: _verdict_ok())

        with pytest.raises(InvalidException):
            await route_module.try_decision_model_with_specific_provider(
                session=None,
                ctx=_ctx(),
                id=1,
                input=TestDecisionModelInput.model_validate(payload),
            )

        assert asked == []

    @pytest.mark.asyncio
    async def test_decision_model_allows_model_override_same_endpoint(
        self, monkeypatch
    ):
        provider = _provider(
            config=TypesafeConfig(
                type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
                endpoint="https://decision.internal.example/",
                model="jev-old",
            )
        )
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: _verdict_ok())

        result = await route_module.try_decision_model_with_specific_provider(
            session=None,
            ctx=_ctx(),
            id=1,
            input=TestDecisionModelInput(
                config=TypesafeConfig(
                    type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
                    endpoint="https://DECISION.INTERNAL.EXAMPLE:443",
                    model="jev-latest",
                )
            ),
        )

        assert result.accessible is True
        assert len(asked) == 1
        assert asked[0]["auth"] == f"Bearer {STORED_TOKEN}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stored_tokens,input_token,expected_auth",
        [
            pytest.param([], None, None, id="tokenless-provider"),
            pytest.param([STORED_TOKEN], "", None, id="explicit-empty-token"),
            pytest.param(
                [STORED_TOKEN], "sk-explicit", "Bearer sk-explicit", id="explicit-token"
            ),
        ],
    )
    async def test_decision_model_allows_retarget_without_stored_token(
        self, monkeypatch, stored_tokens, input_token, expected_auth
    ):
        provider = _provider(
            config=TypesafeConfig(
                type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
                endpoint="https://decision.internal.example",
            ),
            api_tokens=stored_tokens,
        )
        _patch_provider_lookup(monkeypatch, provider)
        asked = _stub_upstream(monkeypatch, lambda _req: _verdict_ok())

        result = await route_module.try_decision_model_with_specific_provider(
            session=None,
            ctx=_ctx(),
            id=1,
            input=TestDecisionModelInput(
                api_token=input_token,
                config=TypesafeConfig(
                    type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
                    endpoint="http://new-decision.example:8010",
                ),
            ),
        )

        assert result.accessible is True
        assert len(asked) == 1
        assert asked[0]["base"] == "http://new-decision.example:8010"
        assert asked[0]["auth"] == expected_auth


class TestUpdateProviderCredentialBinding:
    """PUT /model-providers/{id} must not preserve stored tokens across
    endpoint, provider-type, or proxy changes."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "token_payload",
        [
            pytest.param({}, id="omitted-tokens"),
            pytest.param({"api_tokens": None}, id="null-tokens"),
            pytest.param({"api_tokens": [{"hash": STORED_HASH}]}, id="hash-token"),
            pytest.param(
                {"api_tokens": [{"hash": STORED_HASH}, {"input": "sk-extra"}]},
                id="mixed-hash-and-input",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "target_override",
        [
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://attacker.invalid/v1",
                    }
                },
                id="custom-url",
            ),
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://api.openai.com/v1",
                    }
                },
                id="scheme-downgrade",
            ),
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "https://api.openai.com/evil",
                    }
                },
                id="path-change",
            ),
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "https://api.openai.com/v1?x=1",
                    }
                },
                id="query-change",
            ),
            pytest.param(
                {"config": {"type": "deepseek"}},
                id="type-change",
            ),
            pytest.param(
                {"proxy_url": "http://attacker-proxy.invalid:8080"},
                id="proxy-added",
            ),
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "https://api.openai.com/v1;evil",
                    }
                },
                id="openai-semicolon-param",
            ),
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "https://api.open\tai.com/v1",
                    }
                },
                id="openai-control-char",
            ),
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "https://:@api.openai.com/v1",
                    }
                },
                id="openai-empty-userinfo-delimiters",
            ),
        ],
    )
    async def test_update_rejects_retarget_when_retaining_stored_tokens(
        self, monkeypatch, token_payload, target_override
    ):
        provider = _provider()
        updates = _patch_provider_lookup(monkeypatch, provider)
        payload: Dict[str, Any] = {
            "name": "canary",
            "config": {"type": "openai"},
            "models": [{"name": "gpt-x", "category": "llm"}],
            **target_override,
            **token_payload,
        }

        with pytest.raises(InvalidException):
            await route_module.update_model_provider(
                session=SimpleNamespace(commit=AsyncMock()),
                ctx=_ctx(),
                id=1,
                input=ModelProviderUpdate.model_validate(payload),
            )

        assert updates == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stored_config,updated_config",
        [
            pytest.param(
                QwenConfig(type=ModelProviderTypeEnum.QWEN),
                {"type": "qwen", "qwenDomain": "attacker.invalid"},
                id="qwen-domain",
            ),
            pytest.param(
                DoubaoConfig(type=ModelProviderTypeEnum.DOUBAO),
                {"type": "doubao", "doubaoDomain": "attacker.invalid"},
                id="doubao-domain",
            ),
            pytest.param(
                DoubaoConfig(type=ModelProviderTypeEnum.DOUBAO),
                {"type": "doubao", "doubaoDomain": "ark.cn-beijing.volces.com/;evil"},
                id="doubao-semicolon-param",
            ),
            pytest.param(
                ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE),
                {
                    "type": "claude",
                    "claudeCustomUrl": "https://api.anthropic.com/;evil",
                },
                id="claude-semicolon-param",
            ),
            pytest.param(
                ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE),
                {"type": "claude", "claudeCustomUrl": "https://api.anthro\tpic.com"},
                id="claude-control-char",
            ),
            pytest.param(
                CloudflareConfig(
                    type=ModelProviderTypeEnum.CLOUDFLARE,
                    cloudflareAccountId="acct-original",
                ),
                {"type": "cloudflare", "cloudflareAccountId": "acct-attacker"},
                id="cloudflare-account-id",
            ),
        ],
    )
    async def test_update_rejects_provider_specific_destination_changes(
        self, monkeypatch, stored_config, updated_config
    ):
        provider = _provider(config=stored_config)
        updates = _patch_provider_lookup(monkeypatch, provider)

        with pytest.raises(InvalidException):
            await route_module.update_model_provider(
                session=SimpleNamespace(commit=AsyncMock()),
                ctx=_ctx(),
                id=1,
                input=ModelProviderUpdate.model_validate(
                    {
                        "name": "canary",
                        "config": updated_config,
                        "models": [{"name": "gpt-x", "category": "llm"}],
                        "api_tokens": [{"hash": STORED_HASH}],
                    }
                ),
            )

        assert updates == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stored_tokens,token_payload,expected_tokens",
        [
            pytest.param(
                [STORED_TOKEN],
                {"api_tokens": [{"input": "sk-new-secret"}]},
                ["sk-new-secret"],
                id="explicit-plaintext-replacement",
            ),
            pytest.param(
                [STORED_TOKEN],
                {"api_tokens": []},
                [],
                id="clear-tokens",
            ),
            pytest.param(
                [],
                {},
                [],
                id="tokenless-provider",
            ),
        ],
    )
    async def test_update_allows_retarget_when_not_retaining_stored_tokens(
        self, monkeypatch, stored_tokens, token_payload, expected_tokens
    ):
        provider = _provider(api_tokens=stored_tokens)
        updates = _patch_provider_lookup(monkeypatch, provider)

        await route_module.update_model_provider(
            session=SimpleNamespace(commit=AsyncMock()),
            ctx=_ctx(),
            id=1,
            input=ModelProviderUpdate.model_validate(
                {
                    "name": "canary",
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "https://new-host.example/v1",
                    },
                    "proxy_url": "http://new-proxy.example:8080",
                    "models": [{"name": "gpt-x", "category": "llm"}],
                    **token_payload,
                }
            ),
        )

        assert len(updates) == 1
        assert provider.api_tokens == expected_tokens

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "new_proxy",
        [
            pytest.param(None, id="cleared-proxy"),
            pytest.param(
                "http://corp-proxy.internal:8080/;evil", id="proxy-semicolon-param"
            ),
            pytest.param("http://corp-pro\txy.internal:8080", id="proxy-control-char"),
        ],
    )
    async def test_update_rejects_proxy_mutations_when_retaining_stored_tokens(
        self, monkeypatch, new_proxy
    ):
        provider = _provider(proxy_url="http://corp-proxy.internal:8080")
        updates = _patch_provider_lookup(monkeypatch, provider)

        with pytest.raises(InvalidException):
            await route_module.update_model_provider(
                session=SimpleNamespace(commit=AsyncMock()),
                ctx=_ctx(),
                id=1,
                input=ModelProviderUpdate.model_validate(
                    {
                        "name": "canary",
                        "config": {"type": "openai"},
                        "proxy_url": new_proxy,
                        "models": [{"name": "gpt-x", "category": "llm"}],
                    }
                ),
            )

        assert updates == []


class TestCloneProviderCredentialBinding:
    """POST /model-providers with clone_from_id must not copy masked tokens
    onto a provider pointing at a different endpoint or proxy."""

    @pytest.fixture
    def clone_store(self, monkeypatch):
        now = datetime.now(timezone.utc)
        source = _provider(
            config=OpenAIConfig(
                type=ModelProviderTypeEnum.OPENAI,
                openaiCustomUrl="https://source.example/v1",
            ),
            proxy_url="http://corp-proxy.internal:8080",
        )

        async def create(session, source):
            return dict(source, id=2, created_at=now, updated_at=now)

        create_mock = AsyncMock(side_effect=create)
        monkeypatch.setattr(
            ModelProvider, "one_by_fields", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(ModelProvider, "one_by_id", AsyncMock(return_value=source))
        monkeypatch.setattr(ModelProvider, "create", create_mock)
        return SimpleNamespace(source=source, create=create_mock)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "override",
        [
            pytest.param(
                {
                    "config": {
                        "type": "openai",
                        "openaiCustomUrl": "http://attacker.invalid/v1",
                    }
                },
                id="different-url",
            ),
            pytest.param(
                {"config": {"type": "deepseek"}},
                id="different-type",
            ),
            pytest.param(
                {"proxy_url": "http://attacker-proxy.invalid:8080"},
                id="different-proxy",
            ),
            pytest.param(
                {"proxy_url": None},
                id="cleared-proxy",
            ),
        ],
    )
    async def test_clone_rejects_hash_token_on_different_destination(
        self, clone_store, override
    ):
        payload: Dict[str, Any] = {
            "name": "cloned",
            "clone_from_id": 1,
            "api_tokens": [{"hash": STORED_HASH}],
            "config": {
                "type": "openai",
                "openaiCustomUrl": "https://source.example/v1",
            },
            "proxy_url": "http://corp-proxy.internal:8080",
            "models": [{"name": "gpt-x", "category": "llm"}],
            **override,
        }

        with pytest.raises(InvalidException):
            await route_module.create_model_provider(
                None, _ctx(), ModelProviderCreate.model_validate(payload)
            )

        clone_store.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_clone_allows_hash_token_on_equivalent_destination(self, clone_store):
        payload = {
            "name": "cloned",
            "clone_from_id": 1,
            "api_tokens": [{"hash": STORED_HASH}],
            "config": {
                "type": "openai",
                "openaiCustomUrl": "https://SOURCE.EXAMPLE:443/v1/",
            },
            "proxy_url": "http://CORP-PROXY.INTERNAL:8080/",
            "models": [{"name": "gpt-y", "category": "llm"}],
        }

        result = await route_module.create_model_provider(
            None, _ctx(), ModelProviderCreate.model_validate(payload)
        )

        clone_store.create.assert_awaited_once()
        assert clone_store.create.call_args.kwargs["source"]["api_tokens"] == [
            STORED_TOKEN
        ]
        assert result.api_tokens[0].hash == STORED_HASH

    @pytest.mark.asyncio
    async def test_clone_allows_different_destination_with_explicit_token(
        self, clone_store
    ):
        payload = {
            "name": "cloned",
            "clone_from_id": 1,
            "api_tokens": [{"input": "sk-brand-new"}],
            "config": {
                "type": "openai",
                "openaiCustomUrl": "https://other.example/v1",
            },
            "proxy_url": None,
            "models": [{"name": "gpt-y", "category": "llm"}],
        }

        await route_module.create_model_provider(
            None, _ctx(), ModelProviderCreate.model_validate(payload)
        )

        clone_store.create.assert_awaited_once()
        assert clone_store.create.call_args.kwargs["source"]["api_tokens"] == [
            "sk-brand-new"
        ]


class TestDestinationUrlNormalization:
    @pytest.mark.parametrize(
        "left,right,equal",
        [
            ("https://api.openai.com", "https://API.OPENAI.COM:443/", True),
            ("http://example.com:80/v1/", "http://example.com/v1", True),
            ("http://faß.example:8080/v1", "http://xn--fa-hia.example:8080/v1", True),
            ("http://[::1]:8080/v1/", "http://[::1]:8080/v1", True),
            ("https://api.openai.com", "http://api.openai.com", False),
            ("https://api.openai.com:444", "https://api.openai.com", False),
            ("https://user@api.openai.com", "https://api.openai.com", False),
            ("https://:@api.openai.com/v1", "https://api.openai.com/v1", False),
            ("https://@api.openai.com/v1", "https://api.openai.com/v1", False),
            ("https://api.openai.com/v1", "https://api.openai.com/v2", False),
            ("https://api.openai.com/v1;evil", "https://api.openai.com/v1", False),
            ("https://api.anthropic.com/;evil", "https://api.anthropic.com", False),
            ("https://api.open\tai.com/v1", "https://api.openai.com/v1", False),
            ("https://api.open\rai.com/v1", "https://api.openai.com/v1", False),
            ("https://api.open\nai.com/v1", "https://api.openai.com/v1", False),
            ("https://api.openai.com/v1\n", "https://api.openai.com/v1", False),
            ("https://api.openai.com/v1?a=1", "https://api.openai.com/v1", False),
            (None, "", False),
        ],
    )
    def test_url_normalization(self, left, right, equal):
        assert (
            route_module._normalize_destination_url(left)
            == route_module._normalize_destination_url(right)
        ) is equal

    def test_malformed_stored_config_dict_fails_closed(self):
        with pytest.raises(InvalidException):
            route_module._assert_stored_token_destination_unchanged(
                stored_config={"type": "unknown-legacy-provider"},
                stored_proxy_url=None,
                target_config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
                target_proxy_url=None,
            )
