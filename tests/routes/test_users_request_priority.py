"""A user's inference request priority: the class an administrator grants and
the policy that goes with it, both reaching the row on create and update, a
new user starting at the baseline, and neither settable on themselves
through ``/users/me``.
"""

from datetime import datetime
from types import SimpleNamespace

import pytest

from gpustack.api.exceptions import InvalidException
from gpustack.routes import users
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.users import UserSelfUpdate, UserUpdate

NORMAL, HIGH, URGENT = 3, 2, 9
_CLASSES = {NORMAL: "normal", HIGH: "high", URGENT: "urgent"}


class _Session:
    async def exec(self, statement):
        return SimpleNamespace(first=lambda: None)

    async def commit(self):
        pass

    async def refresh(self, instance):
        pass


async def _no_password_change(session, user_id):
    return False


async def _one_by_id(session, class_id):
    # The classes table: what a class id has to be found in.
    if class_id in _CLASSES:
        return SimpleNamespace(id=class_id, name=_CLASSES[class_id], value=0)
    return None


async def _default(session):
    # The classes table: the one marked default, ``normal`` here.
    return SimpleNamespace(id=NORMAL, name=_CLASSES[NORMAL], value=0)


async def _all_by_fields(session, extra_conditions=None):
    return [
        SimpleNamespace(id=class_id, name=name, value=class_id)
        for class_id, name in _CLASSES.items()
    ]


def _stub_classes(monkeypatch):
    monkeypatch.setattr(users, "lock_request_priority_class", _one_by_id)
    monkeypatch.setattr(users.RequestPriorityClass, "one_by_id", _one_by_id)
    monkeypatch.setattr(users.RequestPriorityClass, "all_by_fields", _all_by_fields)
    monkeypatch.setattr(users, "default_request_priority_class", _default)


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
        request_priority_class_id=None,
        request_priority_policy="DECREASE_ONLY",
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
@pytest.mark.parametrize(
    "sent, expected", [(None, NORMAL), (URGENT, URGENT), (HIGH, HIGH)]
)
async def test_create_user_stores_the_class_and_starts_at_the_baseline(
    monkeypatch, sent, expected
):
    """A class named is stored; none named is the default class, so that a
    new user is never without one."""
    _stub_classes(monkeypatch)
    created = _stub_create(monkeypatch)
    user_in = users.UserCreate(
        username="alice", password="Secret#123", request_priority_class_id=sent
    )

    public = await users.create_user(session=_Session(), user_in=user_in)

    assert created["user"].request_priority_class_id == expected
    assert created["user"].request_priority_policy == "DECREASE_ONLY"
    assert public.request_priority_class_id == expected
    # Resolved for display: the name and value of the class on the row.
    assert public.request_priority_class_name == _CLASSES[expected]
    assert public.request_priority == expected


@pytest.mark.asyncio
async def test_create_user_stores_the_policy_by_its_value(monkeypatch):
    _stub_classes(monkeypatch)
    created = _stub_create(monkeypatch)
    user_in = users.UserCreate(
        username="alice",
        password="Secret#123",
        request_priority_class_id=HIGH,
        request_priority_policy="CEILING",
    )

    await users.create_user(session=_Session(), user_in=user_in)

    assert created["user"].request_priority_policy == "CEILING"


@pytest.mark.asyncio
async def test_a_class_that_does_not_exist_is_refused(monkeypatch):
    _stub_classes(monkeypatch)
    _stub_create(monkeypatch)
    user_in = users.UserCreate(
        username="alice", password="Secret#123", request_priority_class_id=999
    )

    with pytest.raises(InvalidException):
        await users.create_user(session=_Session(), user_in=user_in)


@pytest.mark.asyncio
async def test_an_unknown_class_on_update_is_the_clients_error_not_a_crash(
    monkeypatch,
):
    """The class is checked inside the update's transaction; a class that
    does not exist is still the client's to put right, not a 500."""
    _stub_classes(monkeypatch)
    user = _existing_user()
    _stub_update(monkeypatch, user)

    with pytest.raises(InvalidException) as raised:
        await users.update_user(
            session=_Session(),
            id=4,
            user_in=UserUpdate(username="alice", request_priority_class_id=999),
        )

    assert not isinstance(raised.value, users.InternalServerErrorException)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent, stored_before, expected_after",
    [
        (URGENT, None, URGENT),
        # An omitted field leaves the stored value alone.
        (..., HIGH, HIGH),
        # An explicit null clears it: no class, no priority.
        (None, HIGH, None),
    ],
)
async def test_update_user_writes_only_what_was_sent(
    monkeypatch, sent, stored_before, expected_after
):
    """The PUT is a partial update: what the client left out must survive."""
    _stub_classes(monkeypatch)
    user = _existing_user(request_priority_class_id=stored_before)
    writes = _stub_update(monkeypatch, user)
    fields = {"username": "alice"}
    if sent is not ...:
        fields["request_priority_class_id"] = sent

    await users.update_user(session=_Session(), id=4, user_in=UserUpdate(**fields))

    assert user.request_priority_class_id == expected_after
    if sent is ...:
        assert "request_priority_class_id" not in writes[0]
    else:
        assert writes[0]["request_priority_class_id"] == sent
    # Left out, the policy is not written either -- and stays a string.
    assert user.request_priority_policy == "DECREASE_ONLY"


@pytest.mark.asyncio
async def test_update_user_writes_the_policy_by_its_value(monkeypatch):
    _stub_classes(monkeypatch)
    user = _existing_user()
    writes = _stub_update(monkeypatch, user)

    await users.update_user(
        session=_Session(),
        id=4,
        user_in=UserUpdate(
            username="alice",
            request_priority_class_id=HIGH,
            request_priority_policy="FIXED",
        ),
    )

    assert writes[0]["request_priority_policy"] == "FIXED"
    assert user.request_priority_policy == "FIXED"


def test_a_user_cannot_set_their_own_class_or_policy():
    """The self-update schema has neither field, so values sent to
    ``/users/me`` are dropped rather than written."""
    update = UserSelfUpdate.model_validate(
        {
            "full_name": "Alice",
            "request_priority_class_id": URGENT,
            "request_priority_policy": "CEILING",
        }
    )

    assert "request_priority_class_id" not in update.model_dump()
    assert "request_priority_policy" not in update.model_dump()
