"""The request priority class an API key runs as: chosen by its owner within
what the owner was granted, or by a platform administrator for any key.

The grant is a class plus a policy on the owner. ``FIXED`` leaves the owner
no choice; the other two let a key be named a class at or below the owner's,
and the check runs on the key's create and on its update alike.
"""

from datetime import datetime
from types import SimpleNamespace

import pytest

from gpustack.api.exceptions import ForbiddenException, InvalidException
from gpustack.routes import api_keys
from gpustack.schemas.api_keys import ApiKey, ApiKeyCreate, ApiKeyUpdate
from gpustack.schemas.users import User

CRITICAL, HIGH, NORMAL, BATCH = 1, 2, 3, 4
_CLASSES = {CRITICAL: 40, HIGH: 20, NORMAL: 0, BATCH: -40}


class _Session:
    async def exec(self, statement):
        return SimpleNamespace(first=lambda: None)


async def _class_by_id(session, class_id):
    if class_id not in _CLASSES:
        return None
    return SimpleNamespace(id=class_id, value=_CLASSES[class_id], name=f"c{class_id}")


@pytest.fixture
def classes(monkeypatch):
    monkeypatch.setattr(api_keys, "lock_request_priority_class", _class_by_id)
    # The owner's class, read for the ceiling.
    monkeypatch.setattr(api_keys.RequestPriorityClass, "one_by_id", _class_by_id)


def _owner(policy="DECREASE_ONLY", class_id=HIGH):
    return User(
        id=7,
        name="alice",
        request_priority_class_id=class_id,
        request_priority_policy=policy,
    )


@pytest.mark.asyncio
async def test_inheriting_needs_no_check(classes):
    assert await api_keys.ensure_key_class_allowed(_Session(), _owner(), None) is None


@pytest.mark.asyncio
async def test_a_class_that_does_not_exist_is_refused(classes):
    with pytest.raises(InvalidException):
        await api_keys.ensure_key_class_allowed(_Session(), _owner(), 999)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["DECREASE_ONLY", "CEILING"])
@pytest.mark.parametrize("class_id", [HIGH, NORMAL, BATCH])
async def test_the_owner_may_name_a_class_at_or_below_their_own(
    classes, policy, class_id
):
    owner = _owner(policy=policy)

    assert (
        await api_keys.ensure_key_class_allowed(_Session(), owner, class_id) == class_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["DECREASE_ONLY", "CEILING"])
async def test_the_owner_may_not_name_a_class_above_their_own(classes, policy):
    with pytest.raises(ForbiddenException) as raised:
        await api_keys.ensure_key_class_allowed(
            _Session(), _owner(policy=policy), CRITICAL
        )
    # The refusal names both: what was asked for, and the ceiling.
    assert "'c1' (40)" in raised.value.message
    assert "'c2' (20)" in raised.value.message


@pytest.mark.asyncio
async def test_a_fixed_owner_may_not_name_any_class_even_below(classes):
    with pytest.raises(ForbiddenException) as raised:
        await api_keys.ensure_key_class_allowed(
            _Session(), _owner(policy="FIXED"), BATCH
        )
    assert "fixed" in raised.value.message


@pytest.mark.asyncio
async def test_an_owner_without_a_class_may_not_name_one(classes):
    with pytest.raises(ForbiddenException) as raised:
        await api_keys.ensure_key_class_allowed(
            _Session(), _owner(class_id=None), BATCH
        )
    assert "none" in raised.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["FIXED", "DECREASE_ONLY", "CEILING"])
async def test_an_administrator_is_held_to_the_owners_grant(classes, policy):
    # A key is never where a priority is raised, by whoever writes it: an
    # administrator who wants a key above its owner raises the owner. The
    # check reads the owner alone, so there is no administrator to pass.
    with pytest.raises(ForbiddenException):
        await api_keys.ensure_key_class_allowed(
            _Session(), _owner(policy=policy, class_id=None), CRITICAL
        )


def _ctx(user, current_principal_id=None):
    return SimpleNamespace(
        user=user, current_principal_id=current_principal_id, org_role=None
    )


def _stub_key_persistence(monkeypatch):
    """Capture the row the create route builds and the write the update route
    makes, in place of the database."""
    captured = {}

    async def one_by_fields(session, fields):
        return None

    async def one_by_field(session, field, value):
        return None

    async def create(session, api_key, auto_commit=True):
        api_key.id = 58
        api_key.created_at = api_key.updated_at = datetime(2026, 1, 1)
        captured["created"] = api_key
        return api_key

    async def one_by_id(session, key_id, options=None):
        return captured.get("existing")

    class FakeService:
        def __init__(self, session):
            pass

        async def update(self, api_key, source=None):
            captured["updated"] = dict(source)
            for name, value in source.items():
                setattr(api_key, name, value)

    monkeypatch.setattr(ApiKey, "one_by_fields", one_by_fields)
    monkeypatch.setattr(ApiKey, "one_by_field", one_by_field)
    monkeypatch.setattr(ApiKey, "one_by_id", one_by_id)
    monkeypatch.setattr(ApiKey, "create", create)
    monkeypatch.setattr(api_keys, "APIKeyService", FakeService)
    return captured


@pytest.mark.asyncio
async def test_create_stores_the_class_the_owner_was_allowed(classes, monkeypatch):
    captured = _stub_key_persistence(monkeypatch)

    public = await api_keys.create_api_key(
        session=_Session(),
        ctx=_ctx(_owner()),
        key_in=ApiKeyCreate(name="k", request_priority_class_id=NORMAL),
    )

    assert captured["created"].request_priority_class_id == NORMAL
    assert public.request_priority_class_id == NORMAL


@pytest.mark.asyncio
async def test_create_refuses_a_class_above_the_owner(classes, monkeypatch):
    _stub_key_persistence_result = _stub_key_persistence(monkeypatch)

    with pytest.raises(ForbiddenException):
        await api_keys.create_api_key(
            session=_Session(),
            ctx=_ctx(_owner()),
            key_in=ApiKeyCreate(name="k", request_priority_class_id=CRITICAL),
        )
    assert "created" not in _stub_key_persistence_result


@pytest.mark.asyncio
async def test_update_names_a_class_for_the_key_within_the_ceiling(
    classes, monkeypatch
):
    captured = _stub_key_persistence(monkeypatch)
    owner = _owner()
    key = ApiKey(
        id=58,
        name="k",
        user_id=7,
        access_key="ak",
        hashed_secret_key="h",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    key.user = owner
    captured["existing"] = key

    public = await api_keys.update_api_key(
        session=_Session(),
        ctx=_ctx(owner, current_principal_id=None),
        id=58,
        key_in=ApiKeyUpdate(request_priority_class_id=BATCH),
    )

    assert captured["updated"] == {"request_priority_class_id": BATCH}
    assert public.request_priority_class_id == BATCH


@pytest.mark.asyncio
async def test_update_refuses_a_class_above_the_owner_even_for_an_org_owner(
    classes, monkeypatch
):
    """Whoever else may edit the key is held to the owner's line; only a
    platform administrator may raise a key above it."""
    captured = _stub_key_persistence(monkeypatch)
    owner = _owner()
    key = ApiKey(
        id=58,
        name="k",
        user_id=7,
        access_key="ak",
        hashed_secret_key="h",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    key.user = owner
    captured["existing"] = key
    editor = User(id=9, name="org-owner", is_admin=False)
    key.owner_principal_id = 10

    with pytest.raises(ForbiddenException):
        await api_keys.update_api_key(
            session=_Session(),
            ctx=SimpleNamespace(
                user=editor,
                current_principal_id=10,
                org_role=api_keys.OrgRole.OWNER,
            ),
            id=58,
            key_in=ApiKeyUpdate(request_priority_class_id=CRITICAL),
        )
    assert "updated" not in captured


@pytest.mark.asyncio
async def test_update_does_not_let_an_administrator_raise_the_key(classes, monkeypatch):
    captured = _stub_key_persistence(monkeypatch)
    key = ApiKey(
        id=58,
        name="k",
        user_id=7,
        access_key="ak",
        hashed_secret_key="h",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    key.user = _owner()
    captured["existing"] = key
    admin = _ctx(User(id=1, name="admin", is_admin=True), current_principal_id=None)

    # An administrator who wants the key above its owner raises the owner.
    with pytest.raises(ForbiddenException):
        await api_keys.update_api_key(
            session=_Session(),
            ctx=admin,
            id=58,
            key_in=ApiKeyUpdate(request_priority_class_id=CRITICAL),
        )
    assert "updated" not in captured

    # Within the owner's grant, the same administrator's update goes through.
    await api_keys.update_api_key(
        session=_Session(),
        ctx=admin,
        id=58,
        key_in=ApiKeyUpdate(request_priority_class_id=BATCH),
    )
    assert captured["updated"] == {"request_priority_class_id": BATCH}


@pytest.mark.asyncio
async def test_a_key_without_an_owner_cannot_be_given_a_class(classes):
    """The owner's grant is the ceiling; with no owner there is none, so a
    class is refused as a client error rather than failing on the owner."""
    with pytest.raises(ForbiddenException):
        await api_keys.ensure_key_class_allowed(_Session(), None, CRITICAL)
    assert await api_keys.ensure_key_class_allowed(_Session(), None, None) is None
