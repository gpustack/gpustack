import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import InvalidException, NotFoundException
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_provider as route_module
from gpustack.schemas.model_provider import (
    ModelProviderCreate,
    ModelProviderTypeEnum,
    ModelProviderUpdate,
    OpenAIConfig,
)
from gpustack.schemas.principals import OrgRole, PrincipalType

SOURCE_TOKEN = "test-source-token"
SOURCE_HASH = hashlib.sha256(SOURCE_TOKEN.encode()).hexdigest()


@pytest.fixture
def provider_store(monkeypatch):
    now = datetime.now(timezone.utc)
    source = SimpleNamespace(
        id=7,
        owner_principal_id=10,
        deleted_at=None,
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://destination.example/v1",
        ),
        proxy_url=None,
        api_tokens=[SOURCE_TOKEN, "test-unselected-token"],
    )
    lookup = AsyncMock(return_value=source)

    async def create(session, source):
        return dict(source, id=8, created_at=now, updated_at=now)

    create_mock = AsyncMock(side_effect=create)
    monkeypatch.setattr(
        route_module.ModelProvider, "one_by_fields", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(route_module.ModelProvider, "one_by_id", lookup)
    monkeypatch.setattr(route_module.ModelProvider, "create", create_mock)
    monkeypatch.setattr(route_module, "platform_principal_id", lambda: 1)
    return SimpleNamespace(source=source, lookup=lookup, create=create_mock)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_id,is_admin,source_state,allowed",
    [
        pytest.param(20, False, "active", False, id="other-org"),
        pytest.param(10, False, "active", True, id="same-org"),
        pytest.param(20, True, "active", False, id="admin-scoped-other-org"),
        pytest.param(10, True, "active", True, id="admin-scoped-same-org"),
        pytest.param(None, True, "active", True, id="admin-all-orgs"),
        pytest.param(10, False, "deleted", False, id="deleted-same-org"),
        pytest.param(20, False, "deleted", False, id="deleted-other-org"),
        pytest.param(None, True, "deleted", False, id="deleted-admin-all-orgs"),
        pytest.param(10, False, "missing", False, id="missing"),
    ],
)
async def test_clone_source_access(
    provider_store, org_id, is_admin, source_state, allowed
):
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=is_admin,
        current_principal_id=org_id,
        org_role=OrgRole.OWNER,
    )
    if source_state == "deleted":
        provider_store.source.deleted_at = datetime.now(timezone.utc)
    elif source_state == "missing":
        provider_store.lookup.return_value = None
    input = ModelProviderCreate.model_validate(
        {
            "name": "cloned",
            "clone_from_id": 7,
            "api_tokens": [{"hash": SOURCE_HASH}],
            "config": {
                "type": "openai",
                "openaiCustomUrl": "https://destination.example/v1",
            },
            "models": [{"name": "x", "category": "llm"}],
        }
    )

    if not allowed:
        with pytest.raises(NotFoundException) as raised:
            await route_module.create_model_provider(None, ctx, input)
        assert raised.value.status_code == 404
        assert raised.value.message == "provider 7 to clone from not found"
        provider_store.create.assert_not_awaited()
        return

    result = await route_module.create_model_provider(None, ctx, input)

    provider_store.create.assert_awaited_once()
    saved = provider_store.create.call_args.kwargs["source"]
    assert saved["owner_principal_id"] == (org_id or 1)
    assert saved["api_tokens"] == [SOURCE_TOKEN]
    assert saved["config"]["openaiCustomUrl"] == "https://destination.example/v1"
    assert result.api_tokens[0].hash == SOURCE_HASH
    assert result.api_tokens[0].input is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config,proxy_url,expected",
    [
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://1.2.3.4:99999/v1"},
            None,
            "openaiCustomUrl has an invalid port",
            id="url-port",
        ),
        # urlparse().port accepts 0, but 0 is not a destination port.
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://1.2.3.4:0/v1"},
            None,
            "openaiCustomUrl has an invalid port",
            id="url-port-zero",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "192.168.50.14/v1"},
            None,
            "openaiCustomUrl must be an absolute URL",
            id="url-without-scheme",
        ),
        # No gateway object can carry credentials, and the 400 must not echo
        # them back.
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://user:pass@1.2.3.4/v1"},
            None,
            "openaiCustomUrl must not embed credentials",
            id="url-credentials",
        ),
        # get_base_url() drops the query and fragment before parsing, so the
        # raw openaiCustomUrl is checked too: the value is written into the
        # ai-proxy plugin config verbatim.
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://host:8080/v1?api_key=SECRET"},
            None,
            "openaiCustomUrl must not include a query or fragment",
            id="url-query",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://host/v1#frag"},
            None,
            "openaiCustomUrl must not include a query or fragment",
            id="url-fragment",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://host/?x=1"},
            None,
            "openaiCustomUrl must not include a query or fragment",
            id="url-query-only",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": " http://host/v1"},
            None,
            "openaiCustomUrl must not have leading or trailing whitespace",
            id="url-leading-whitespace",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://exa mple/v1"},
            None,
            "openaiCustomUrl must not contain whitespace",
            id="url-space-in-host",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://exa\tmple/v1"},
            None,
            "openaiCustomUrl must not contain whitespace",
            id="url-tab-in-host",
        ),
        pytest.param(
            {"type": "openai", "openaiCustomUrl": "http://host/v1?"},
            None,
            "openaiCustomUrl must not include a query or fragment",
            id="url-empty-query",
        ),
        # Every provider type renders through get_base_url(), not only OpenAI;
        # the 400 names the field that supplied the endpoint.
        pytest.param(
            {
                "type": "ollama",
                "ollamaServerHost": "ollama.example.com",
                "ollamaServerPort": 99999,
            },
            None,
            "ollamaServerHost/ollamaServerPort has an invalid port",
            id="other-provider-endpoint",
        ),
        pytest.param(
            {"type": "azure", "azureServiceUrl": "http://1.2.3.4:99999/v1"},
            None,
            "azureServiceUrl has an invalid port",
            id="azure-endpoint-field-name",
        ),
        pytest.param(
            {"type": "dify", "difyApiUrl": "http://host/v1?x=1"},
            None,
            "difyApiUrl must not include a query or fragment",
            id="dify-endpoint-field-name",
        ),
        pytest.param(
            {"type": "openai"},
            "http://proxy.example.com:99999",
            "proxy_url has an invalid port",
            id="proxy-port",
        ),
        pytest.param(
            {"type": "openai"},
            "ftp://proxy.example.com",
            "proxy_url must be an absolute URL",
            id="proxy-scheme",
        ),
    ],
)
async def test_create_rejects_unusable_endpoint(
    provider_store, config, proxy_url, expected
):
    # An endpoint the gateway cannot render must not be persisted: its
    # registry is derived from these two fields.
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=20,
        org_role=OrgRole.OWNER,
    )
    input = ModelProviderCreate.model_validate(
        {
            "name": "bad-endpoint",
            "proxy_url": proxy_url,
            "api_tokens": [{"input": "test-new-token"}],
            "config": config,
            "models": [{"name": "x", "category": "llm"}],
        }
    )

    with pytest.raises(InvalidException) as raised:
        await route_module.create_model_provider(None, ctx, input)

    assert expected in raised.value.message
    assert "user:pass" not in raised.value.message
    assert "SECRET" not in raised.value.message
    provider_store.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proxy_url", ["socks5://127.0.0.1:1080", "socks5h://127.0.0.1:1080"]
)
async def test_create_accepts_socks5_proxy(provider_store, proxy_url):
    # socks5/socks5h are how httpx dials outbound provider calls, so they must
    # not be rejected the way a non-proxy URL is.
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=20,
        org_role=OrgRole.OWNER,
    )
    input = ModelProviderCreate.model_validate(
        {
            "name": "socks-proxy",
            "proxy_url": proxy_url,
            "api_tokens": [{"input": "test-new-token"}],
            "config": {"type": "openai"},
            "models": [{"name": "x", "category": "llm"}],
        }
    )

    await route_module.create_model_provider(None, ctx, input)

    provider_store.create.assert_awaited_once()
    saved = provider_store.create.call_args.kwargs["source"]
    assert saved["proxy_url"] == proxy_url


@pytest.mark.asyncio
async def test_create_accepts_authenticated_proxy(provider_store):
    # An authenticated corporate proxy is a valid outbound proxy: httpx honours
    # the userinfo, and the gateway entry renders the host alone.
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=20,
        org_role=OrgRole.OWNER,
    )
    proxy_url = "http://user:pass@proxy.example.com:8080"
    input = ModelProviderCreate.model_validate(
        {
            "name": "auth-proxy",
            "proxy_url": proxy_url,
            "api_tokens": [{"input": "test-new-token"}],
            "config": {"type": "openai"},
            "models": [{"name": "x", "category": "llm"}],
        }
    )

    await route_module.create_model_provider(None, ctx, input)

    provider_store.create.assert_awaited_once()
    saved = provider_store.create.call_args.kwargs["source"]
    assert saved["proxy_url"] == proxy_url


@pytest.mark.asyncio
async def test_update_rejects_unusable_endpoint(monkeypatch):
    # The update path shares validate_provider: a bad endpoint must not be
    # persisted on PUT either.
    stored = SimpleNamespace(
        id=5,
        name="p",
        config=SimpleNamespace(type=SimpleNamespace(value="openai")),
        models=[],
        api_tokens=[],
        owner_principal_id=10,
        deleted_at=None,
    )
    monkeypatch.setattr(
        route_module.ModelProvider, "one_by_id", AsyncMock(return_value=stored)
    )
    monkeypatch.setattr(route_module, "assert_resource_visible", lambda *a, **k: None)
    update = AsyncMock()
    monkeypatch.setattr(route_module.ModelProvider, "update", update)
    input = ModelProviderUpdate.model_validate(
        {
            "name": "p",
            "config": {"type": "openai", "openaiCustomUrl": "http://1.2.3.4:99999/v1"},
            "models": [{"name": "x", "category": "llm"}],
        }
    )

    with pytest.raises(InvalidException) as raised:
        await route_module.update_model_provider(
            session=object(), ctx=SimpleNamespace(), id=5, input=input
        )

    assert "openaiCustomUrl has an invalid port" in raised.value.message
    update.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_without_clone(provider_store):
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=20,
        org_role=OrgRole.OWNER,
    )
    input = ModelProviderCreate.model_validate(
        {
            "name": "new-provider",
            "api_tokens": [{"input": "test-new-token"}],
            "config": {"type": "openai"},
            "models": [{"name": "x", "category": "llm"}],
        }
    )

    result = await route_module.create_model_provider(None, ctx, input)

    provider_store.lookup.assert_not_awaited()
    provider_store.create.assert_awaited_once()
    saved = provider_store.create.call_args.kwargs["source"]
    assert saved["owner_principal_id"] == 20
    assert saved["api_tokens"] == ["test-new-token"]
    assert result.owner_principal_id == 20


@pytest.mark.asyncio
async def test_create_without_tokens_is_tokenless(provider_store):
    # The request body may omit api_tokens entirely. The stored row is then
    # tokenless, and the create response -- the public view -- must describe
    # it rather than fail validation, otherwise the row is persisted yet the
    # caller sees a 500 and the listing breaks from then on.
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=20,
        org_role=OrgRole.OWNER,
    )
    input = ModelProviderCreate.model_validate(
        {
            "name": "npu-bge",
            "config": {
                "type": "openai",
                "openaiCustomUrl": "http://192.168.10.120:8101/v1",
            },
            "models": [{"name": "bge-m3-npu", "category": "embedding"}],
        }
    )

    result = await route_module.create_model_provider(None, ctx, input)

    saved = provider_store.create.call_args.kwargs["source"]
    assert saved["api_tokens"] == []
    assert result.api_tokens == []
