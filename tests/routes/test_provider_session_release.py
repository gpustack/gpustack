"""Verify provider proxy/test endpoints release DB read sessions before external I/O
and gateway_client reuses a lightweight unverified TLS context."""

import ssl
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.gpu_instances import gateway_client
from gpustack.routes import cloud_credentials as cloud_credentials_route
from gpustack.routes import model_provider as model_provider_route
from gpustack.schemas.clusters import CloudCredential, ClusterProvider
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
    ProviderModel,
    ProviderModelsInput,
    TestDecisionModelInput as DecisionModelProbeInput,
    TestProviderModelInput as ProviderModelProbeInput,
    TypesafeConfig,
)
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType


def _owner_ctx(principal_id: int) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=principal_id,
        org_role=OrgRole.OWNER,
    )


@pytest.mark.asyncio
async def test_cloud_credential_proxy_releases_read_transaction_before_upstream_io(
    monkeypatch,
):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda c: SQLModel.metadata.create_all(
                c,
                tables=[
                    Principal.__table__,
                    CloudCredential.__table__,
                ],
            )
        )

    try:
        async with AsyncSession(engine, expire_on_commit=False) as setup:
            org = Principal(name="org", kind=PrincipalType.ORG)
            setup.add(org)
            await setup.commit()
            await setup.refresh(org)

            cred = CloudCredential(
                name="do-cred",
                provider=ClusterProvider.DigitalOcean,
                key="ak",
                secret="sk",
                options={},
                owner_principal_id=org.id,
            )
            setup.add(cred)
            await setup.commit()
            await setup.refresh(cred)

        mock_provider = MagicMock()
        mock_provider.get_api_endpoint.return_value = "https://api.digitalocean.com/"
        mock_provider.process_header.side_effect = lambda _k, _s, _opts, hdrs: dict(
            hdrs
        )
        monkeypatch.setattr(
            cloud_credentials_route,
            "factory",
            MagicMock(get=MagicMock(return_value=[mock_provider])),
        )

        in_tx_during_proxy = []

        async with AsyncSession(engine, expire_on_commit=False) as route_session:

            async def fake_proxy_to(_request, _url, _header_modifier):
                in_tx_during_proxy.append(route_session.in_transaction())
                return SimpleNamespace(status_code=200, headers=MagicMock())

            monkeypatch.setattr(cloud_credentials_route, "proxy_to", fake_proxy_to)
            request = MagicMock()
            request.query_params = {}
            await cloud_credentials_route.proxy_cluster_provider_api(
                request=request,
                session=route_session,
                ctx=_owner_ctx(org.id),
                id=cred.id,
                path="v2/account",
            )

        assert in_tx_during_proxy == [False]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_model_provider_probe_routes_release_read_transaction_before_http_io(
    monkeypatch,
):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda c: SQLModel.metadata.create_all(
                c,
                tables=[
                    Principal.__table__,
                    ModelProvider.__table__,
                ],
            )
        )

    try:
        async with AsyncSession(engine, expire_on_commit=False) as setup:
            org = Principal(name="org", kind=PrincipalType.ORG)
            setup.add(org)
            await setup.commit()
            await setup.refresh(org)

            openai_provider = ModelProvider(
                name="openai-p",
                owner_principal_id=org.id,
                api_tokens=["sk-secret"],
                models=[ProviderModel(name="gpt-4o-mini", category="llm")],
                config=OpenAIConfig(
                    type=ModelProviderTypeEnum.OPENAI,
                    openaiCustomUrl="https://api.example.com/v1",
                ),
            )
            decision_provider = ModelProvider(
                name="decision-p",
                owner_principal_id=org.id,
                api_tokens=["sk-dec"],
                models=[ProviderModel(name="jev-latest", category="decision")],
                config=TypesafeConfig(
                    type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
                    model="jev-latest",
                ),
            )
            setup.add_all([openai_provider, decision_provider])
            await setup.commit()
            await setup.refresh(openai_provider)
            await setup.refresh(decision_provider)

        ctx = _owner_ctx(org.id)
        observed_in_tx = []

        async with AsyncSession(engine, expire_on_commit=False) as s1:

            async def fake_get_models(_input):
                observed_in_tx.append(("get_models", s1.in_transaction()))
                return SimpleNamespace(data=[])

            monkeypatch.setattr(
                model_provider_route, "get_models_from_provider", fake_get_models
            )
            await model_provider_route.get_models_from_specific_provider(
                session=s1,
                ctx=ctx,
                id=openai_provider.id,
                input=ProviderModelsInput(),
            )

        async with AsyncSession(engine, expire_on_commit=False) as s2:

            async def fake_try_model(_input):
                observed_in_tx.append(("test_model", s2.in_transaction()))
                return SimpleNamespace(model_name="gpt-4o-mini", accessible=True)

            monkeypatch.setattr(
                model_provider_route, "try_model_with_provider", fake_try_model
            )
            await model_provider_route.try_model_with_specific_provider(
                session=s2,
                ctx=ctx,
                id=openai_provider.id,
                input=ProviderModelProbeInput(model_name="gpt-4o-mini"),
            )

        async with AsyncSession(engine, expire_on_commit=False) as s3:

            async def fake_try_decision(*_args, **_kwargs):
                observed_in_tx.append(("test_decision", s3.in_transaction()))
                return SimpleNamespace(model_name="jev-latest", accessible=True)

            monkeypatch.setattr(
                model_provider_route, "_try_decision_model", fake_try_decision
            )
            await model_provider_route.try_decision_model_with_specific_provider(
                session=s3,
                ctx=ctx,
                id=decision_provider.id,
                input=DecisionModelProbeInput(),
            )

        assert observed_in_tx == [
            ("get_models", False),
            ("test_model", False),
            ("test_decision", False),
        ]
    finally:
        await engine.dispose()


def test_gateway_client_ssl_context_is_cached_without_loading_default_ca_bundle(
    monkeypatch,
):
    if hasattr(gateway_client._ssl_context, "cache_clear"):
        gateway_client._ssl_context.cache_clear()

    def forbid_default_context(*_args, **_kwargs):
        raise AssertionError(
            "ssl.create_default_context() must not be called for CERT_NONE unix socket TLS"
        )

    monkeypatch.setattr(ssl, "create_default_context", forbid_default_context)

    first = gateway_client._ssl_context()
    second = gateway_client._ssl_context()

    assert first is second
    assert first.check_hostname is False
    assert first.verify_mode == ssl.CERT_NONE
