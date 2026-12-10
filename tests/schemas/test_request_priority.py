"""The inference request priority: a user's default, and a key's grant of one.

Three things carry the weight: the value is bounded to what the engines
accept, ``None`` stays distinct from ``0`` all the way to the column, and a
priority reaches a key through the grant endpoint and nothing else.
"""

from datetime import datetime

import pytest
from pydantic import ValidationError

from gpustack.routes.api_key_request_priorities import APIKeyRequestPriorityUpdate
from gpustack.schemas.api_keys import ApiKey, ApiKeyCreate, ApiKeyPublic, ApiKeyUpdate
from gpustack.schemas.principals import (
    REQUEST_PRIORITY_MAX,
    Principal,
    PrincipalType,
    resolve_request_priority,
)
from gpustack.schemas.users import UserCreate, UserPublic, UserSelfUpdate, UserUpdate


@pytest.mark.parametrize(
    "key_priority, user_priority, expected",
    [
        (50, 10, 50),
        (0, 10, 0),
        (None, 10, 10),
        (None, None, None),
    ],
)
def test_the_grant_overrides_the_user_and_no_grant_inherits(
    key_priority, user_priority, expected
):
    assert resolve_request_priority(key_priority, user_priority) == expected


def test_the_bound_is_what_the_engines_accept():
    assert REQUEST_PRIORITY_MAX == 2**31 - 1


_SURFACES = [
    (UserUpdate, "request_priority", {"username": "alice"}),
    (UserCreate, "request_priority", {"username": "alice"}),
    (APIKeyRequestPriorityUpdate, "priority", {}),
]


@pytest.mark.parametrize("model, field, kwargs", _SURFACES)
@pytest.mark.parametrize("value", [0, 1, REQUEST_PRIORITY_MAX])
def test_every_surface_accepts_the_whole_range(model, field, kwargs, value):
    surface = model(**kwargs, **{field: value})

    assert getattr(surface, field) == value


@pytest.mark.parametrize("model, field, kwargs", _SURFACES)
@pytest.mark.parametrize("value", [-1, REQUEST_PRIORITY_MAX + 1, "soon", 1.5])
def test_every_surface_refuses_a_value_the_engines_would_reject(
    model, field, kwargs, value
):
    with pytest.raises(ValidationError):
        model(**kwargs, **{field: value})


def test_the_users_priority_is_none_not_zero_when_omitted():
    """Zero is a configured value -- a key granted 0 overrides an inherited
    default -- so the absence of one has to stay distinguishable from it."""
    assert UserUpdate(username="alice").request_priority is None


def test_the_keys_own_surfaces_cannot_carry_a_priority():
    """Granting is its own endpoint. A client that sends the field to the
    key's create or update gets it ignored, never stored."""
    assert "request_priority" not in ApiKeyCreate.model_fields
    assert "request_priority" not in ApiKeyUpdate.model_fields
    assert not hasattr(ApiKeyCreate(name="k", request_priority=5), "request_priority")
    # What the key's update route writes is this dump and nothing else.
    sent = ApiKeyUpdate.model_validate(
        {"description": "renamed", "request_priority": 5}
    )
    assert sent.model_dump(exclude_unset=True) == {"description": "renamed"}


def test_the_users_column_is_nullable_so_none_reaches_the_database():
    column = Principal.__table__.c.request_priority

    assert column.nullable
    assert column.server_default is None


def test_the_keys_column_is_nullable_so_none_reaches_the_database():
    """A grant is a column on the key, so there is one per key by construction
    and it leaves with the key; NULL is the key that inherits."""
    column = ApiKey.__table__.c.request_priority

    assert column.nullable
    assert column.server_default is None
    assert ApiKey(name="k").request_priority is None


def test_the_keys_priority_is_read_back_off_its_public_row():
    """Read with the key, so no endpoint of its own is needed."""
    assert "request_priority" in ApiKeyPublic.model_fields
    assert ApiKeyPublic.model_fields["request_priority"].default is None


def test_the_priority_is_readable_back_off_a_user():
    principal = Principal(
        kind=PrincipalType.USER,
        id=2,
        name="alice",
        request_priority=40,
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    assert UserPublic.model_validate(principal).request_priority == 40


def test_the_self_update_surface_has_no_priority_field():
    """It is administrator-granted. Not being a field of the schema at all is
    what keeps ``/users/me`` from writing it, whatever a client sends."""
    assert "request_priority" not in UserSelfUpdate.model_fields
