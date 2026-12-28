"""Token handling on ``PUT /model-providers/{id}``.

``api_tokens`` on the update body is tri-state: omitted / null keeps the
stored tokens, ``[]`` clears them (a self-hosted service may not require
auth), a non-empty list replaces them. Every outcome must also serialise
through the public view, which is what the caller and the listing read.
"""

import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import gpustack.routes.model_provider as route_module
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    ModelProviderUpdate,
    OpenAIConfig,
    ProviderModel,
)

STORED_TOKEN = "stored-token"
STORED_HASH = hashlib.sha256(STORED_TOKEN.encode()).hexdigest()


def _config():
    return OpenAIConfig(
        type=ModelProviderTypeEnum.OPENAI,
        openaiCustomUrl="http://10.0.0.1:8101/v1",
    )


def _models():
    return [ProviderModel(name="m", category="embedding")]


def _provider(api_tokens):
    now = datetime.now(timezone.utc)
    return ModelProvider(
        id=5,
        owner_principal_id=1,
        name="p",
        created_at=now,
        updated_at=now,
        config=_config(),
        models=_models(),
        api_tokens=list(api_tokens),
    )


@pytest.fixture
def stored_provider(monkeypatch):
    provider = _provider([STORED_TOKEN])
    updates = []

    async def update(self, session, source, **kwargs):
        updates.append(dict(source))
        for key, value in source.items():
            setattr(self, key, value)

    monkeypatch.setattr(ModelProvider, "one_by_id", _lookup(provider))
    monkeypatch.setattr(ModelProvider, "update", update)
    monkeypatch.setattr(route_module, "assert_resource_visible", lambda *a, **k: None)
    return SimpleNamespace(row=provider, updates=updates)


def _lookup(provider):
    async def one_by_id(cls, session, id, **kw):
        return provider

    return classmethod(one_by_id)


def _ctx():
    return SimpleNamespace()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_stored,expected_updates",
    [
        pytest.param({}, [STORED_TOKEN], 0, id="omitted-keeps-stored"),
        pytest.param({"api_tokens": None}, [STORED_TOKEN], 0, id="null-keeps-stored"),
        pytest.param({"api_tokens": []}, [], 1, id="empty-clears"),
        pytest.param(
            {"api_tokens": [{"hash": STORED_HASH}]},
            [STORED_TOKEN],
            1,
            id="hash-keeps-stored",
        ),
    ],
)
async def test_update_token_semantics(
    stored_provider, payload, expected_stored, expected_updates
):
    input = ModelProviderUpdate.model_validate(
        {
            "name": "p",
            "config": {"type": "openai", "openaiCustomUrl": "http://10.0.0.1:8101/v1"},
            "models": [{"name": "m", "category": "embedding"}],
            **payload,
        }
    )

    result = await route_module.update_model_provider(
        session=SimpleNamespace(commit=AsyncMock()), ctx=_ctx(), id=5, input=input
    )

    assert stored_provider.row.api_tokens == expected_stored
    # The stored tokens are only written when the body carries a token list;
    # an omitted field must never be turned into an implicit clear.
    assert len(stored_provider.updates) == 1
    assert ("api_tokens" in stored_provider.updates[0]) == (expected_updates == 1)
    if expected_updates:
        assert stored_provider.updates[0]["api_tokens"] == expected_stored
    expected_hashes = [
        hashlib.sha256(token.encode()).hexdigest() for token in expected_stored
    ]
    assert [token.hash for token in result.api_tokens] == expected_hashes
