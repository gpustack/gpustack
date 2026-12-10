"""A user's default inference request priority: an administrator-granted field
that reaches the row on create and update, and that a user cannot set on
themselves through ``/users/me``.
"""

from datetime import datetime
from types import SimpleNamespace

import pytest

from gpustack.routes import users
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.users import UserSelfUpdate, UserUpdate


class _Session:
    async def exec(self, statement):
        return SimpleNamespace(first=lambda: None)

    async def commit(self):
        pass

    async def refresh(self, instance):
        pass


async def _no_password_change(session, user_id):
    return False


def _stub_create(monkeypatch):
    """Capture the row create_user builds instead of persisting it."""
    created = {}

    async def fake_create(session, user, auto_commit=True):
        user.id = 4
        user.created_at = user.updated_at = datetime(2026, 1, 1)
        created["user"] = user
        return user

    async def fake_set_password(session, user_id, password, **kwargs):
        pass

    monkeypatch.setattr(users.User, "create", fake_create)
    monkeypatch.setattr(users, "set_password", fake_set_password)
    monkeypatch.setattr(users, "is_password_change_required", _no_password_change)
    return created


def _existing_user(**overrides):
    fields = dict(
        id=4,
        name="alice",
        is_active=True,
        is_admin=False,
        source="Local",
        request_priority=None,
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )
    fields.update(overrides)
    return Principal(kind=PrincipalType.USER, **fields)


def _stub_update(monkeypatch, user):
    """Apply the PUT to the row in memory and report what was written."""
    writes = []

    class FakeUserService:
        def __init__(self, session):
            pass

        async def update(self, target, data, auto_commit=True):
            writes.append(data)
            for name, value in data.items():
                setattr(target, name, value)

        async def invalidate_cache(self, target, old_name=None):
            pass

    async def one_by_id(session, user_id):
        return user

    monkeypatch.setattr(users, "UserService", FakeUserService)
    monkeypatch.setattr(users, "is_password_change_required", _no_password_change)
    monkeypatch.setattr(users.User, "one_by_id", one_by_id)
    return writes


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [None, 0, 25])
async def test_create_user_stores_the_request_priority(monkeypatch, sent):
    created = _stub_create(monkeypatch)
    user_in = users.UserCreate(
        username="alice", password="Secret#123", request_priority=sent
    )

    public = await users.create_user(session=_Session(), user_in=user_in)

    assert created["user"].request_priority == sent
    assert public.request_priority == sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent, stored_before, expected_after",
    [
        (30, None, 30),
        # An omitted field leaves the stored value alone.
        (..., 30, 30),
        # An explicit null clears it.
        (None, 30, None),
    ],
)
async def test_update_user_writes_only_what_was_sent(
    monkeypatch, sent, stored_before, expected_after
):
    """The PUT is a partial update: what the client left out must survive."""
    user = _existing_user(request_priority=stored_before)
    writes = _stub_update(monkeypatch, user)
    fields = {"username": "alice"}
    if sent is not ...:
        fields["request_priority"] = sent

    await users.update_user(session=_Session(), id=4, user_in=UserUpdate(**fields))

    assert user.request_priority == expected_after
    if sent is ...:
        assert "request_priority" not in writes[0]
    else:
        assert writes[0]["request_priority"] == sent


def test_a_user_cannot_set_their_own_priority():
    """The self-update schema has no such field, so a value sent to
    ``/users/me`` is dropped rather than written."""
    update = UserSelfUpdate.model_validate(
        {"full_name": "Alice", "request_priority": 100}
    )

    assert "request_priority" not in update.model_dump()
