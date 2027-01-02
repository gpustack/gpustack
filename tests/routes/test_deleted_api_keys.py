"""Deleting an API key keeps its identity in a tombstone table.

The key leaves ``api_keys`` exactly as before -- its uniques stay global,
its read paths do not change -- and ``deleted_api_keys`` gets a copy of its
identity first, in the same transaction. That copy is what lets a usage
report still in flight at flush time resolve the key. Deleting an Org is
refused while it still owns live keys; should the delete proceed anyway, the
keys the database cascade takes are tombstoned the same way.
"""

from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.routes import api_keys as routes
from gpustack.routes import organizations
from gpustack.schemas.api_keys import (
    ApiKey,
    ApiKeyCreate,
    ApiKeyListParams,
    ApiKeyUpdate,
    PermissionScope,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.deleted_api_keys import DeletedApiKey
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.security import get_key_pair
from gpustack.server.services import APIKeyService

USER_ID = 1
ORG_ID = 10


class _SessionContext:
    """Stand in for ``async_session()`` so the list route reads the test's session."""

    def __init__(self, session):
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *exc):
        return False


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    # The model's ``owner_principal_id`` foreign key cascades like the
    # migration's; SQLite enforces it only with the pragma on.
    event.listen(engine.sync_engine, "connect", _pragma("PRAGMA foreign_keys=ON"))
    async with engine.begin() as conn:
        await conn.run_sync(Principal.__table__.create)
        await conn.run_sync(ApiKey.__table__.create)
        await conn.run_sync(DeletedApiKey.__table__.create)
        await conn.run_sync(Cluster.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(
            Principal(id=USER_ID, name="alice", kind=PrincipalType.USER, is_admin=False)
        )
        s.add(Principal(id=ORG_ID, name="acme", kind=PrincipalType.ORG, is_admin=False))
        await s.commit()
        yield s
    await engine.dispose()


def _pragma(statement):
    def _execute(dbapi_connection, _record):
        dbapi_connection.execute(statement)

    return _execute


@pytest.fixture
def ctx():
    return SimpleNamespace(
        user=Principal(
            id=USER_ID, name="alice", kind=PrincipalType.USER, is_admin=False
        ),
        current_principal_id=ORG_ID,
        org_role=OrgRole.OWNER,
    )


@pytest.fixture
def plain_request():
    return SimpleNamespace(state=SimpleNamespace(api_key=None))


async def _key(session, *, name="team", access_key):
    key = ApiKey(
        name=name,
        user_id=USER_ID,
        owner_principal_id=ORG_ID,
        access_key=access_key,
        hashed_secret_key=f"hash-{access_key}",
        is_custom=True,
        scope=[PermissionScope.ALL],
    )
    session.add(key)
    await session.commit()
    await session.refresh(key)
    return key


async def _tombstones(session):
    return (await session.exec(select(DeletedApiKey))).all()


async def _live_key_ids(session):
    """The rows actually in api_keys. ``one_by_id`` goes through the identity
    map, which still holds an object the database cascade removed."""
    return (await session.exec(select(ApiKey.id))).all()


def _identity(row):
    return (
        row.id,
        row.access_key,
        row.name,
        row.is_custom,
        row.user_id,
        row.owner_principal_id,
    )


@pytest.mark.asyncio
async def test_delete_writes_a_tombstone_and_removes_the_live_row(session, ctx):
    key = await _key(session, access_key="ak-delete")

    await routes.delete_api_key(session=session, ctx=ctx, id=key.id)

    assert await ApiKey.one_by_id(session, key.id) is None
    (tombstone,) = await _tombstones(session)
    assert _identity(tombstone) == (key.id, "ak-delete", "team", True, USER_ID, ORG_ID)
    assert tombstone.deleted_at is not None


@pytest.mark.asyncio
async def test_a_second_delete_is_404_and_leaves_the_tombstone_alone(session, ctx):
    key = await _key(session, access_key="ak-twice")
    await routes.delete_api_key(session=session, ctx=ctx, id=key.id)
    (tombstone,) = await _tombstones(session)

    with pytest.raises(NotFoundException):
        await routes.delete_api_key(session=session, ctx=ctx, id=key.id)

    (again,) = await _tombstones(session)
    assert again.deleted_at == tombstone.deleted_at


@pytest.mark.asyncio
async def test_update_of_a_deleted_key_is_404(session, ctx, plain_request):
    key = await _key(session, access_key="ak-update")
    await routes.delete_api_key(session=session, ctx=ctx, id=key.id)

    with pytest.raises(NotFoundException):
        await routes.update_api_key(
            request=plain_request,
            session=session,
            ctx=ctx,
            id=key.id,
            key_in=ApiKeyUpdate(description="edited after deletion"),
        )


@pytest.mark.asyncio
async def test_list_and_watch_are_unchanged_by_the_tombstone(session, ctx, monkeypatch):
    """The list reads api_keys, where the deleted key no longer is, and the
    watch streams the same table with the same filters as before."""
    key = await _key(session, access_key="ak-list")
    await routes.delete_api_key(session=session, ctx=ctx, id=key.id)
    monkeypatch.setattr(routes, "async_session", lambda: _SessionContext(session))
    captured = {}

    def fake_streaming(model, ctx, **kwargs):
        captured["fields"] = kwargs["fields"]
        return "stream"

    monkeypatch.setattr(routes, "tenant_streaming", fake_streaming)

    page = await routes.get_api_keys(ctx=ctx, params=ApiKeyListParams(), user_id=None)
    assert page.items == []
    await routes.get_api_keys(
        ctx=ctx, params=ApiKeyListParams(watch=True), user_id=None
    )
    assert captured["fields"] == {"owner_principal_id": ORG_ID}


@pytest.mark.asyncio
async def test_recreating_the_same_name_and_custom_value_succeeds(
    session, ctx, plain_request
):
    """The tombstone is not a live row: neither duplicate check sees it, and
    the recreated key is the one that authenticates under the value."""
    custom = "gpustack_recreated_custom_value"
    access_key, _ = get_key_pair(custom)
    old = await _key(session, access_key=access_key)
    await routes.delete_api_key(session=session, ctx=ctx, id=old.id)

    created = await routes.create_api_key(
        request=plain_request,
        session=session,
        ctx=ctx,
        key_in=ApiKeyCreate(name="team", custom=custom),
    )

    resolved = await APIKeyService(session).get_by_access_key(access_key)
    assert resolved is not None
    assert resolved.id == created.id
    assert resolved.deleted_at is None
    (tombstone,) = await _tombstones(session)
    assert _identity(tombstone) == (old.id, access_key, "team", True, USER_ID, ORG_ID)


@pytest.mark.asyncio
async def test_an_org_with_live_keys_is_refused_and_writes_no_tombstone(
    session, monkeypatch
):
    key = await _key(session, access_key="ak-org")
    monkeypatch.setattr(organizations, "_has_resources", _blockers(["api_keys"]))

    with pytest.raises(ConflictException):
        await organizations.delete_organization(session, ORG_ID)

    assert [key.id] == await _live_key_ids(session)
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_an_org_delete_tombstones_the_keys_the_cascade_takes(
    session, monkeypatch
):
    """Past the resource check (the window before the delete, or a caller
    that has none), the keys naming the Org are tombstoned before the
    delete; the rows go with the database cascade, which the migrations put
    on ``owner_principal_id``."""
    key = await _key(session, access_key="ak-org-cascade")
    monkeypatch.setattr(organizations, "_has_resources", _blockers([]))

    await organizations.delete_organization(session, ORG_ID)

    assert await Principal.one_by_id(session, ORG_ID) is None
    assert await _live_key_ids(session) == []
    (tombstone,) = await _tombstones(session)
    assert _identity(tombstone) == (
        key.id,
        "ak-org-cascade",
        "team",
        True,
        USER_ID,
        ORG_ID,
    )


def _blockers(names):
    async def _has_resources(session, owner_principal_id):
        return list(names)

    return _has_resources
