"""Unit tests for usage-attribution helpers in ``api/middlewares.py``.

Focus: the direct (cookie-authed) path's ``X-Organization-Id`` validation,
which guards ``consumer_principal_id`` against a spoofed / non-existent
principal id that would otherwise violate the FK and roll back the whole
usage flush batch.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api import middlewares
from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.schemas.model_usage import OperationEnum


class _FakeSessionCtx:
    """Minimal ``async with async_session() as session`` stand-in — the real
    session is never touched because ``resolve_tenant_context`` is stubbed."""

    async def __aenter__(self):
        return SimpleNamespace()

    async def __aexit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def _stub_async_session(monkeypatch):
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _FakeSessionCtx())


def _stub_tenant_context(monkeypatch, *, result=None, exc=None):
    async def _fake(request, user, x_organization_id=None, session=None):
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr("gpustack.api.tenant.resolve_tenant_context", _fake)


_REQUEST = SimpleNamespace(state=SimpleNamespace())
_USER = SimpleNamespace(id=5, is_admin=False)


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_returns_validated_id(monkeypatch):
    # A member acting in org 7 → validated current_principal_id → carried.
    _stub_tenant_context(monkeypatch, result=SimpleNamespace(current_principal_id=7))
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") == "7"


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_none_when_no_context(monkeypatch):
    # Admin with no effective org context → None → collector fallback applies.
    _stub_tenant_context(monkeypatch, result=SimpleNamespace(current_principal_id=None))
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") is None


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_nonexistent_id_dropped(monkeypatch):
    # A stale / spoofed id that doesn't resolve to a principal must NOT be
    # trusted — resolve_tenant_context raises NotFound, we swallow it and return
    # None so the FK can't be violated.
    _stub_tenant_context(
        monkeypatch, exc=NotFoundException(message="Organization 999999999 not found")
    )
    assert (
        await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "999999999")
        is None
    )


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_non_member_dropped(monkeypatch):
    # A real org the caller isn't a member of → Forbidden → dropped (no
    # mis-donation), falls back to the caller.
    _stub_tenant_context(
        monkeypatch, exc=ForbiddenException(message="Not a member of organization 7")
    )
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") is None


@pytest.mark.asyncio
async def test_record_model_usage_allows_anonymous_caller(monkeypatch):
    recorded = []

    async def _fake_accumulate(metrics):
        recorded.extend(metrics)

    resolve_org = AsyncMock(return_value="42")
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", _fake_accumulate)
    monkeypatch.setattr(middlewares, "_resolve_direct_consumer_org", resolve_org)

    request = SimpleNamespace(
        state=SimpleNamespace(
            model=SimpleNamespace(id=1, name="qwen3", cluster_id=2),
            model_route_id=9,
        ),
        headers={"x-organization-id": "42"},
    )
    usage = SimpleNamespace(
        total_tokens=15,
        prompt_tokens=10,
        completion_tokens=5,
        prompt_tokens_details=None,
    )

    await middlewares.record_model_usage(request, usage, OperationEnum.CHAT_COMPLETION)

    resolve_org.assert_not_awaited()
    assert len(recorded) == 1
    metric = recorded[0]
    assert metric.user_id is None
    assert metric.access_key is None
    assert metric.organization_id is None
    assert metric.model_route_id == 9
