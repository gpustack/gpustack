"""The inference request priority: a class a user is granted, and one a key names.

Three things carry the weight: the class is an id on every surface and the
policy one of three names; ``None`` stays distinct from the baseline all the
way to the column; and what a request runs with follows from the policy,
which is decided in one function.
"""

from datetime import datetime

import pytest
from pydantic import ValidationError

from gpustack.schemas.api_keys import ApiKey, ApiKeyCreate, ApiKeyPublic, ApiKeyUpdate
from gpustack.schemas.principals import (
    REQUEST_PRIORITY_MAX,
    REQUEST_PRIORITY_MIN,
    Principal,
    PrincipalType,
    RequestPriorityPolicyEnum,
    class_within_ceiling,
    key_class_selection_allowed,
    resolve_request_priority,
)
from gpustack.schemas.users import (
    UserCreate,
    UserPublic,
    UserSelfUpdate,
    UserUpdate,
)

FIXED = RequestPriorityPolicyEnum.FIXED.value
DECREASE_ONLY = RequestPriorityPolicyEnum.DECREASE_ONLY.value
CEILING = RequestPriorityPolicyEnum.CEILING.value


@pytest.mark.parametrize(
    "policy, key_value, user_value, expected",
    [
        # Fixed: the key is not consulted.
        (FIXED, 50, 10, 10),
        (FIXED, None, 10, 10),
        (FIXED, -5, 10, 10),
        # Decrease only: a key without a class starts at the user's.
        (DECREASE_ONLY, None, 10, 10),
        (DECREASE_ONLY, 5, 10, 5),
        (DECREASE_ONLY, -20, 10, -20),
        # Ceiling: a key without a class starts at the baseline, and the
        # user's class is only how far it may be raised.
        (CEILING, None, 40, 0),
        (CEILING, 30, 40, 30),
        (CEILING, -40, 40, -40),
        # The baseline is where a key starts under CEILING, but the user's
        # class is still the bound: a user below the baseline has no key
        # above it.
        (CEILING, None, -20, -20),
        # The bound holds at run time: a key left above its owner by an
        # earlier grant, or by a class since lowered, runs at the user's.
        (DECREASE_ONLY, 50, 10, 10),
        (CEILING, 50, 10, 10),
        (None, 50, 10, 10),
        # A user without a class has no priority, whatever the key says.
        (DECREASE_ONLY, 10, None, None),
        (CEILING, 10, None, None),
        (FIXED, None, None, None),
        # No policy stated is the default: the user's class, lowerable.
        (None, 5, 10, 5),
        (None, None, 10, 10),
    ],
)
def test_what_a_request_runs_with_follows_the_policy(
    policy, key_value, user_value, expected
):
    assert resolve_request_priority(key_value, user_value, policy) == expected


def test_a_fixed_user_cannot_choose_a_class_for_a_key():
    assert key_class_selection_allowed(FIXED) is False
    assert key_class_selection_allowed(DECREASE_ONLY) is True
    assert key_class_selection_allowed(CEILING) is True
    assert key_class_selection_allowed(None) is True


@pytest.mark.parametrize(
    "class_value, ceiling, expected",
    [(10, 10, True), (5, 10, True), (-40, 10, True), (20, 10, False)],
)
def test_a_key_may_name_a_class_at_or_below_the_users(class_value, ceiling, expected):
    assert class_within_ceiling(class_value, ceiling) is expected


def test_the_bound_is_the_configured_one_not_what_the_gateway_carries():
    """The gateway carries any 32-bit integer, negative included; what an
    operator may set is a product range around the baseline, 0."""
    assert (REQUEST_PRIORITY_MIN, REQUEST_PRIORITY_MAX) == (-100, 100)


def test_a_user_is_created_at_the_baseline_class_with_a_choosing_policy():
    assert UserCreate(username="alice").request_priority_class_id is None
    assert (
        UserCreate(username="alice").request_priority_policy
        == RequestPriorityPolicyEnum.DECREASE_ONLY
    )


@pytest.mark.parametrize("policy", ["FIXED", "DECREASE_ONLY", "CEILING"])
def test_the_policy_is_named_by_its_value_on_every_surface(policy):
    assert (
        UserUpdate(
            username="alice", request_priority_policy=policy
        ).request_priority_policy.value
        == policy
    )


@pytest.mark.parametrize("policy", ["fixed", "SOMETIMES", "", 3])
def test_a_policy_outside_the_three_is_refused(policy):
    with pytest.raises(ValidationError):
        UserUpdate(username="alice", request_priority_policy=policy)


def test_the_self_update_surface_has_neither_field():
    """Both are administrator-granted. Not being a field of the schema at all
    is what keeps ``/users/me`` from writing them, whatever a client sends."""
    assert "request_priority_class_id" not in UserSelfUpdate.model_fields
    assert "request_priority_policy" not in UserSelfUpdate.model_fields


def test_the_users_class_is_nullable_and_the_policy_has_a_default():
    """NULL on the class is "none granted", which differs from the baseline
    class; the policy is never NULL, so every row reads as one."""
    column = Principal.__table__.c.request_priority_class_id
    assert column.nullable
    assert column.server_default is None

    policy = Principal.__table__.c.request_priority_policy
    assert policy.nullable is False
    assert str(policy.server_default.arg) == DECREASE_ONLY


def test_the_keys_class_is_nullable_so_none_reaches_the_database():
    """The class is a column on the key, so there is one per key by
    construction and it leaves with the key; NULL is the key that inherits."""
    column = ApiKey.__table__.c.request_priority_class_id
    assert column.nullable
    assert column.server_default is None
    assert ApiKey(name="k").request_priority_class_id is None


def test_the_keys_class_is_carried_by_its_own_create_and_update_and_read_back():
    """Within the owner's policy, which the route decides; the field itself
    is on the payload, and reading it needs no endpoint of its own."""
    assert (
        ApiKeyCreate(name="k", request_priority_class_id=3).request_priority_class_id
        == 3
    )
    assert "request_priority_class_id" in ApiKeyUpdate.model_fields
    assert "request_priority_class_id" in ApiKeyPublic.model_fields
    assert "request_priority" not in ApiKeyPublic.model_fields


def test_the_priority_is_readable_back_off_a_user():
    principal = Principal(
        kind=PrincipalType.USER,
        id=2,
        name="alice",
        request_priority_class_id=7,
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    public = UserPublic.model_validate(principal)
    assert public.request_priority_class_id == 7
    # Filled by the route from the class; not on the row.
    assert public.request_priority_class_name is None
    assert public.request_priority is None
