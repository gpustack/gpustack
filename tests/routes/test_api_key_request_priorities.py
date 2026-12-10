"""The request-priority grant of an API key: its endpoint, and who may call it.

The endpoint is the only way to give a key a priority, so what it has to get
right is narrow and absolute: no other caller reaches it, a key that is gone
is not granted, and every write drops the cached grant the request path reads.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import IntegrityError

from gpustack.api.auth import get_admin_user
from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.routes import api_key_request_priorities as routes
from gpustack.schemas.api_key_request_priorities import (
    APIKeyRequestPriority,
    APIKeyRequestPriorityUpdate,
)
from gpustack.server import services


def _key(**overrides):
    fields = {
        "id": 5,
        "owner_principal_id": 10,
        "deleted_at": None,
        "name": "team-key",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _Store:
    """The key and grant rows the endpoints read, and the writes they make."""

    def __init__(self, key, grant=None):
        self.key = key
        self.grant = grant
        self.invalidated = []
        self.created = []
        self.deleted = []

    def install(self, monkeypatch):
        async def one_by_id(session, key_id):
            return self.key

        async def one_by_fields(session, fields):
            return self.grant

        async def create(session, source, **kwargs):
            self.created.append(source)
            source.id = 90
            source.created_at = source.updated_at = datetime(2026, 1, 1)
            self.grant = source
            return source

        async def delete(session, soft=False, auto_commit=True):
            self.deleted.append(self.grant)
            self.grant = None

        # ``_service`` is the bound instance; the rows being written are this
        # store's, not the service's.
        async def invalidate(_service, api_key_id):
            self.invalidated.append(api_key_id)

        monkeypatch.setattr(routes.ApiKey, "one_by_id", one_by_id)
        monkeypatch.setattr(
            routes.APIKeyRequestPriority, "one_by_fields", one_by_fields
        )
        monkeypatch.setattr(routes.APIKeyRequestPriority, "create", create)
        monkeypatch.setattr(routes.APIKeyRequestPriority, "delete", delete)
        monkeypatch.setattr(
            services.APIKeyRequestPriorityService, "invalidate", invalidate
        )


ADMIN = SimpleNamespace(id=1)


def test_the_router_is_closed_to_everyone_but_platform_admins():
    """The whole of the permission lives here: the key's own create and update
    endpoints have no priority field, so nothing else has to check."""
    assert any(dep.dependency is get_admin_user for dep in routes.router.dependencies)
    for route in routes.router.routes:
        assert any(dep.dependency is get_admin_user for dep in route.dependencies)


@pytest.mark.asyncio
async def test_granting_records_the_priority_the_key_and_the_grantor(monkeypatch):
    store = _Store(_key())
    store.install(monkeypatch)

    public = await routes.set_api_key_request_priority(
        session=object(),
        key_id=5,
        grant_in=APIKeyRequestPriorityUpdate(priority=50),
        admin=ADMIN,
    )

    assert (public.api_key_id, public.priority, public.granted_by) == (5, 50, 1)
    assert store.created[0].owner_principal_id == 10
    assert store.invalidated == [5]


@pytest.mark.asyncio
async def test_granting_again_replaces_rather_than_duplicates(monkeypatch):
    """One row per key: a second grant is the same fact with a new value."""
    existing = APIKeyRequestPriority(
        id=90,
        api_key_id=5,
        priority=50,
        granted_by=1,
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    store = _Store(_key(), grant=existing)
    store.install(monkeypatch)
    update = AsyncMock()
    monkeypatch.setattr(APIKeyRequestPriority, "update", update)

    await routes.set_api_key_request_priority(
        session=object(),
        key_id=5,
        grant_in=APIKeyRequestPriorityUpdate(priority=7),
        admin=ADMIN,
    )

    assert not store.created
    update.assert_awaited_once()
    assert update.await_args.args[1] == {
        "priority": 7,
        "granted_by": 1,
        "deleted_at": None,
    }
    assert store.invalidated == [5]


@pytest.mark.asyncio
async def test_a_soft_deleted_grant_is_taken_back_over(monkeypatch):
    """The key allows one row, revoked or not. A soft-deleted grant has to be
    revived -- otherwise creating beside it breaks on the unique constraint."""
    revoked = APIKeyRequestPriority(
        id=90,
        api_key_id=5,
        priority=50,
        deleted_at=datetime(2026, 1, 1),
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    store = _Store(_key(), grant=revoked)
    store.install(monkeypatch)
    update = AsyncMock()
    monkeypatch.setattr(APIKeyRequestPriority, "update", update)

    await routes.set_api_key_request_priority(
        session=object(),
        key_id=5,
        grant_in=APIKeyRequestPriorityUpdate(priority=9),
        admin=ADMIN,
    )

    assert not store.created
    assert update.await_args.args[1]["deleted_at"] is None
    assert update.await_args.args[1]["priority"] == 9


@pytest.mark.asyncio
async def test_a_grant_racing_another_one_on_the_same_key_is_a_conflict(monkeypatch):
    """Two admins granting at once: the loser's insert fails on the one-row
    constraint. That is a conflict to re-read after, not a 500."""
    store = _Store(_key())
    store.install(monkeypatch)

    async def create(session, source, **kwargs):
        raise IntegrityError("INSERT", {}, Exception("unique"))

    monkeypatch.setattr(APIKeyRequestPriority, "create", create)
    session = SimpleNamespace(rollback=AsyncMock())

    with pytest.raises(ConflictException):
        await routes.set_api_key_request_priority(
            session=session,
            key_id=5,
            grant_in=APIKeyRequestPriorityUpdate(priority=1),
            admin=ADMIN,
        )

    session.rollback.assert_awaited_once()
    assert not store.invalidated


@pytest.mark.asyncio
async def test_revoking_drops_the_grant_and_its_cache(monkeypatch):
    existing = APIKeyRequestPriority(id=90, api_key_id=5, priority=50)
    store = _Store(_key(), grant=existing)
    store.install(monkeypatch)

    response = await routes.delete_api_key_request_priority(session=object(), key_id=5)

    assert response.status_code == 204
    assert store.deleted == [existing]
    assert store.invalidated == [5]


@pytest.mark.asyncio
async def test_revoking_an_ungranted_key_is_the_outcome_asked_for(monkeypatch):
    store = _Store(_key())
    store.install(monkeypatch)

    response = await routes.delete_api_key_request_priority(session=object(), key_id=5)

    assert response.status_code == 204
    assert not store.deleted and not store.invalidated


@pytest.mark.asyncio
async def test_reading_an_ungranted_key_is_not_found(monkeypatch):
    store = _Store(_key())
    store.install(monkeypatch)

    with pytest.raises(NotFoundException):
        await routes.get_api_key_request_priority(session=object(), key_id=5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key", [None, _key(deleted_at=datetime(2026, 1, 1))], ids=["missing", "deleted"]
)
@pytest.mark.parametrize(
    "call",
    [
        lambda: routes.get_api_key_request_priority(session=object(), key_id=5),
        lambda: routes.set_api_key_request_priority(
            session=object(),
            key_id=5,
            grant_in=APIKeyRequestPriorityUpdate(priority=1),
            admin=ADMIN,
        ),
        lambda: routes.delete_api_key_request_priority(session=object(), key_id=5),
    ],
    ids=["get", "put", "delete"],
)
async def test_a_key_that_is_gone_cannot_be_granted(monkeypatch, key, call):
    """A deleted key no longer authenticates anywhere, so a grant on it would
    be a row that reads as live and is never used."""
    store = _Store(key)
    store.install(monkeypatch)

    with pytest.raises(NotFoundException):
        await call()

    assert not store.created and not store.invalidated


def _stub_table(monkeypatch, grant):
    session = SimpleNamespace(expunge=lambda row: None)
    lookup = AsyncMock(return_value=grant)
    monkeypatch.setattr(services.APIKeyRequestPriority, "one_by_fields", lookup)
    return services.APIKeyRequestPriorityService(session=session), lookup


@pytest.mark.asyncio
async def test_a_key_without_a_grant_reads_as_none_and_stays_cached(monkeypatch):
    """No grant is the common case on the request path. ``locked_cached``
    never stores None, so the service caches the absence as a sentinel; a
    caller must still see None, never the sentinel."""
    service, lookup = _stub_table(monkeypatch, None)
    await service.invalidate(9_001)

    assert await service.granted_priority(9_001) is None
    assert await service.granted_priority(9_001) is None
    # The second read was answered from the cache.
    assert lookup.await_count == 1


@pytest.mark.asyncio
async def test_a_grant_reads_back_as_its_priority(monkeypatch):
    service, _lookup = _stub_table(monkeypatch, SimpleNamespace(priority=30))
    await service.invalidate(9_002)

    assert await service.granted_priority(9_002) == 30
