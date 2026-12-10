"""The administrator-only endpoints that set and revoke a key's priority.

Reading one needs no endpoint: the value is a column on the key and rides
with it to whoever may already see the key. What these tests pin down is
the other half -- that these two routes are the whole of the permission to
change it.
"""

from datetime import datetime
from types import SimpleNamespace

import pytest

from gpustack.api.auth import get_admin_user
from gpustack.api.exceptions import NotFoundException
from gpustack.routes import api_key_request_priorities as routes
from gpustack.routes.api_keys import _api_key_to_public
from gpustack.schemas.api_keys import ApiKey


@pytest.fixture
def key(monkeypatch):
    """One live key in the database, and a record of what is written to it."""
    row = ApiKey(
        id=7,
        name="key",
        user_id=2,
        owner_principal_id=10,
        access_key="ak",
        hashed_secret_key="secret",
        deleted_at=None,
    )

    async def one_by_id(session, key_id, **kwargs):
        return row if key_id == row.id else None

    written = []

    async def update(self, api_key, source):
        written.append(dict(source))

    monkeypatch.setattr(routes.ApiKey, "one_by_id", one_by_id)
    monkeypatch.setattr(routes.APIKeyService, "update", update)
    return SimpleNamespace(row=row, written=written)


@pytest.mark.asyncio
async def test_setting_writes_the_priority_to_the_key(key):
    """Through the key's own service, so the cached key -- and the priority
    ``/token-auth`` answers with -- is dropped on every server."""
    response = await routes.set_api_key_request_priority(
        session=object(),
        key_id=7,
        grant_in=routes.APIKeyRequestPriorityUpdate(priority=50),
    )

    assert response.status_code == 204
    assert key.written == [{"request_priority": 50}]


@pytest.mark.asyncio
async def test_setting_again_replaces_the_earlier_priority(key):
    key.row.request_priority = 50

    await routes.set_api_key_request_priority(
        session=object(),
        key_id=7,
        grant_in=routes.APIKeyRequestPriorityUpdate(priority=0),
    )

    # Zero is a configured value, not the absence of one.
    assert key.written == [{"request_priority": 0}]


@pytest.mark.asyncio
async def test_revoking_clears_the_priority(key):
    key.row.request_priority = 50

    response = await routes.delete_api_key_request_priority(session=object(), key_id=7)

    assert response.status_code == 204
    assert key.written == [{"request_priority": None}]


@pytest.mark.asyncio
async def test_revoking_twice_is_not_an_error_and_writes_nothing(key):
    """Already revoked is the outcome asked for."""
    key.row.request_priority = None

    response = await routes.delete_api_key_request_priority(session=object(), key_id=7)

    assert response.status_code == 204
    assert key.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted_at", [datetime(2026, 1, 1), None])
@pytest.mark.parametrize("call", ["set", "delete"])
async def test_a_missing_or_deleted_key_is_not_granted(
    key, monkeypatch, deleted_at, call
):
    """A soft-deleted key must not read as granted: the gateway's tables and
    ``/token-auth`` both refuse it. ``None`` stands for no such key."""

    async def one_by_id(session, key_id, **kwargs):
        return key.row if deleted_at is not None else None

    monkeypatch.setattr(routes.ApiKey, "one_by_id", one_by_id)
    key.row.deleted_at = deleted_at

    with pytest.raises(NotFoundException) as raised:
        if call == "set":
            await routes.set_api_key_request_priority(
                session=object(),
                key_id=7,
                grant_in=routes.APIKeyRequestPriorityUpdate(priority=50),
            )
        else:
            await routes.delete_api_key_request_priority(session=object(), key_id=7)

    assert raised.value.status_code == 404
    assert key.written == []


@pytest.mark.parametrize("value", [-1, 2**31, "soon", 1.5])
def test_a_priority_outside_the_engines_range_is_refused(value):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        routes.APIKeyRequestPriorityUpdate(priority=value)


def test_both_routes_are_closed_to_everyone_but_platform_admins():
    assert {route.path for route in routes.router.routes} == {
        "/{key_id}/request-priority"
    }
    for route in routes.router.routes:
        assert any(dep.dependency is get_admin_user for dep in route.dependencies)


def test_the_priority_is_read_with_the_key():
    """No endpoint of its own: whoever may see the key sees its priority,
    ``None`` standing for "inherits the owner's default"."""
    key = ApiKey(
        id=7,
        name="key",
        user_id=2,
        access_key="ak",
        hashed_secret_key="s",
        is_custom=False,
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    assert _api_key_to_public(key).request_priority is None

    key.request_priority = 50
    assert _api_key_to_public(key).request_priority == 50
