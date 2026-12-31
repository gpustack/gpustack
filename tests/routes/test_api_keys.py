from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ForbiddenException, InvalidException
from gpustack.routes import api_keys
from gpustack.schemas.api_keys import (
    ApiKey,
    ApiKeyCreate,
    ApiKeyListParams,
    ApiKeysPublic,
    ApiKeyUpdate,
    PermissionScope,
)
from gpustack.schemas.common import Pagination
from gpustack.schemas.principals import OrgRole
from gpustack.schemas.users import User


def _request(api_key=None):
    return SimpleNamespace(state=SimpleNamespace(api_key=api_key))


def _ctx(*, user_id=1, is_admin=False, current_principal_id=10, org_role=None):
    return SimpleNamespace(
        user=User(id=user_id, name=f"user-{user_id}", is_admin=is_admin),
        current_principal_id=current_principal_id,
        org_role=org_role,
    )


def _api_key(
    *,
    key_id=10,
    name="key",
    user_id=1,
    owner_principal_id=10,
    scope=None,
    allowed_model_names=None,
    expires_at=None,
    request_priority_class_id=None,
):
    key = ApiKey(
        id=key_id,
        name=name,
        user_id=user_id,
        owner_principal_id=owner_principal_id,
        access_key=f"ak-{key_id}",
        hashed_secret_key=f"hash-{key_id}",
        scope=[PermissionScope.ALL] if scope is None else scope,
        allowed_model_names=allowed_model_names,
        expires_at=expires_at,
        request_priority_class_id=request_priority_class_id,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    key.user = User(id=user_id, name=f"user-{user_id}", is_admin=False)
    return key


class _NoopSession:
    """Stand-in for the session get_api_keys opens via async_session(); the DB
    query itself is monkeypatched, so it only needs the async context manager
    protocol."""

    async def __aenter__(self):
        return object()

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_org_owner_lists_all_api_keys_in_current_org(monkeypatch):
    captured = {}

    async def fake_paginated_by_query(**kwargs):
        captured["fields"] = kwargs["fields"]
        return ApiKeysPublic(
            items=[],
            pagination=Pagination(page=1, perPage=100, total=0, totalPage=0),
        )

    monkeypatch.setattr(ApiKey, "paginated_by_query", fake_paginated_by_query)
    monkeypatch.setattr(api_keys, "async_session", lambda: _NoopSession())

    await api_keys.get_api_keys(
        ctx=_ctx(org_role=OrgRole.OWNER),
        params=ApiKeyListParams(),
        user_id=None,
    )

    assert captured["fields"] == {"owner_principal_id": 10}


@pytest.mark.asyncio
async def test_org_member_lists_only_own_api_keys_in_current_org(monkeypatch):
    captured = {}

    async def fake_paginated_by_query(**kwargs):
        captured["fields"] = kwargs["fields"]
        return ApiKeysPublic(
            items=[],
            pagination=Pagination(page=1, perPage=100, total=0, totalPage=0),
        )

    monkeypatch.setattr(ApiKey, "paginated_by_query", fake_paginated_by_query)
    monkeypatch.setattr(api_keys, "async_session", lambda: _NoopSession())

    await api_keys.get_api_keys(
        ctx=_ctx(user_id=2, org_role=OrgRole.MEMBER),
        params=ApiKeyListParams(),
        user_id=None,
    )

    assert captured["fields"] == {"owner_principal_id": 10, "user_id": 2}


@pytest.mark.asyncio
async def test_org_owner_can_delete_other_users_api_key_in_current_org(monkeypatch):
    """The key's identity is recorded as a tombstone before the hard delete
    takes the row, through the same session."""
    calls = []
    api_key = ApiKey(
        id=5,
        name="team-key",
        user_id=2,
        owner_principal_id=10,
        access_key="access",
        hashed_secret_key="secret",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    monkeypatch.setattr(ApiKey, "one_by_id", AsyncMock(return_value=api_key))

    class FakeDeletedApiKeyService:
        def __init__(self, session):
            self.session = session

        async def record(self, api_keys):
            calls.append(("record", [key.id for key in api_keys]))
            return len(calls)

    class FakeAPIKeyService:
        def __init__(self, session):
            self.session = session

        async def delete(self, api_key):
            calls.append(("delete", api_key.id))

    monkeypatch.setattr(api_keys, "DeletedApiKeyService", FakeDeletedApiKeyService)
    monkeypatch.setattr(api_keys, "APIKeyService", FakeAPIKeyService)

    await api_keys.delete_api_key(
        session=object(),
        ctx=_ctx(user_id=1, org_role=OrgRole.OWNER),
        id=5,
    )

    assert calls == [("record", [5]), ("delete", 5)]


@pytest.mark.asyncio
async def test_admin_all_mode_creates_key_with_null_owner(monkeypatch):
    """Admin without an Org context (no X-Organization-Id) creates an
    untenant-pinned key — ``owner_principal_id`` stays NULL so the
    request resolver falls through to user-based resolution on each
    call (admin → None → ``bypass_tenant_filter``), giving the key
    the same cross-principal reach as the admin's cookie session.
    """
    monkeypatch.setattr(ApiKey, "one_by_fields", AsyncMock(return_value=None))

    captured = {}

    async def fake_create(session, api_key):
        captured["owner_principal_id"] = api_key.owner_principal_id
        captured["user_id"] = api_key.user_id
        api_key.id = 1
        api_key.created_at = datetime(2026, 1, 1)
        api_key.updated_at = datetime(2026, 1, 1)
        return api_key

    monkeypatch.setattr(ApiKey, "create", fake_create)

    await api_keys.create_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(user_id=1, is_admin=True, current_principal_id=None),
        key_in=ApiKeyCreate(name="admin-mgmt"),
    )

    assert captured["owner_principal_id"] is None
    assert captured["user_id"] == 1


@pytest.mark.asyncio
async def test_admin_in_org_act_as_lands_key_in_that_org(monkeypatch):
    """Admin with an Org context (X-Organization-Id set, or any non-admin
    caller) still pins the key to the chosen principal — this is the
    explicit ``act-as Org`` flow, not the cross-principal admin reach."""
    monkeypatch.setattr(ApiKey, "one_by_fields", AsyncMock(return_value=None))

    captured = {}

    async def fake_create(session, api_key):
        captured["owner_principal_id"] = api_key.owner_principal_id
        api_key.id = 2
        api_key.created_at = datetime(2026, 1, 1)
        api_key.updated_at = datetime(2026, 1, 1)
        return api_key

    monkeypatch.setattr(ApiKey, "create", fake_create)

    await api_keys.create_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(user_id=1, is_admin=True, current_principal_id=99),
        key_in=ApiKeyCreate(name="acme-mgmt"),
    )

    assert captured["owner_principal_id"] == 99


def _stub_create_and_update(monkeypatch, existing_key=None):
    captured = {}
    monkeypatch.setattr(ApiKey, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(ApiKey, "one_by_field", AsyncMock(return_value=None))
    monkeypatch.setattr(ApiKey, "one_by_id", AsyncMock(return_value=existing_key))

    async def fake_create(session, api_key):
        api_key.id = 99
        api_key.created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        api_key.updated_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        captured["created"] = api_key
        return api_key

    class FakeAPIKeyService:
        def __init__(self, session):
            self.session = session

        async def update(self, api_key, source=None):
            captured["updated"] = dict(source)
            for field, value in source.items():
                setattr(api_key, field, value)

    monkeypatch.setattr(ApiKey, "create", fake_create)
    monkeypatch.setattr(api_keys, "APIKeyService", FakeAPIKeyService)
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope",
    [
        [PermissionScope.MANAGEMENT],
        [PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        [PermissionScope.ALL],
    ],
)
async def test_create_rejects_management_scope_with_allowed_model_names(
    monkeypatch, scope
):
    captured = _stub_create_and_update(monkeypatch)

    with pytest.raises(InvalidException):
        await api_keys.create_api_key(
            request=_request(),
            session=object(),
            ctx=_ctx(),
            key_in=ApiKeyCreate(
                name="invalid-combo",
                scope=scope,
                allowed_model_names=["small"],
            ),
        )

    assert "created" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,allowed_model_names",
    [
        ([PermissionScope.INFERENCE], ["small"]),
        ([PermissionScope.MANAGEMENT], None),
        ([PermissionScope.MANAGEMENT], []),
        ([PermissionScope.ALL], None),
    ],
)
async def test_create_allows_valid_scope_and_model_combinations(
    monkeypatch, scope, allowed_model_names
):
    captured = _stub_create_and_update(monkeypatch)

    await api_keys.create_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(),
        key_in=ApiKeyCreate(
            name="valid-combo",
            scope=scope,
            allowed_model_names=allowed_model_names,
        ),
    )

    assert captured["created"].scope == scope
    assert captured["created"].allowed_model_names == allowed_model_names


@pytest.mark.asyncio
async def test_update_rejects_combining_management_scope_with_allowed_models(
    monkeypatch,
):
    existing = _api_key(
        key_id=20,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=existing)

    with pytest.raises(InvalidException):
        await api_keys.update_api_key(
            request=_request(),
            session=object(),
            ctx=_ctx(),
            id=20,
            key_in=ApiKeyUpdate(
                scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE]
            ),
        )
    assert "updated" not in captured

    # Clearing allowed_model_names in the same update produces a valid combination.
    await api_keys.update_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(),
        id=20,
        key_in=ApiKeyUpdate(
            scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
            allowed_model_names=None,
        ),
    )
    assert captured["updated"]["allowed_model_names"] is None


@pytest.mark.asyncio
async def test_session_can_edit_description_or_fix_legacy_management_model_key(
    monkeypatch,
):
    existing = _api_key(
        key_id=21,
        scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=existing)

    await api_keys.update_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(),
        id=21,
        key_in=ApiKeyUpdate(description="legacy key"),
    )
    assert captured["updated"] == {"description": "legacy key"}

    await api_keys.update_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(),
        id=21,
        key_in=ApiKeyUpdate(scope=[PermissionScope.INFERENCE]),
    )
    assert captured["updated"] == {"scope": [PermissionScope.INFERENCE]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_scope,target_scope",
    [
        ([PermissionScope.MANAGEMENT], [PermissionScope.ALL]),
        ([PermissionScope.MANAGEMENT], [PermissionScope.INFERENCE]),
        (
            [PermissionScope.MANAGEMENT],
            [PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        ),
        (
            [PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
            [PermissionScope.ALL],
        ),
    ],
)
async def test_api_key_cannot_create_key_with_wider_scope(
    monkeypatch, caller_scope, target_scope
):
    caller = _api_key(key_id=1, scope=caller_scope)
    captured = _stub_create_and_update(monkeypatch)

    with pytest.raises(ForbiddenException):
        await api_keys.create_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            key_in=ApiKeyCreate(name="escalated", scope=target_scope),
        )
    assert "created" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize("expires_in", [None, 0, -10, 7200])
async def test_expiring_api_key_cannot_create_longer_lived_or_permanent_key(
    monkeypatch, expires_in
):
    caller = _api_key(
        key_id=2,
        scope=[PermissionScope.MANAGEMENT],
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=3600),
    )
    captured = _stub_create_and_update(monkeypatch)

    with pytest.raises(ForbiddenException):
        await api_keys.create_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            key_in=ApiKeyCreate(
                name="outlives-caller",
                scope=[PermissionScope.MANAGEMENT],
                expires_in=expires_in,
            ),
        )
    assert "created" not in captured


@pytest.mark.asyncio
async def test_expiring_api_key_can_create_shorter_lived_key_within_scope(monkeypatch):
    caller = _api_key(
        key_id=3,
        scope=[PermissionScope.ALL],
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=3600),
    )
    captured = _stub_create_and_update(monkeypatch)

    await api_keys.create_api_key(
        request=_request(caller),
        session=object(),
        ctx=_ctx(),
        key_in=ApiKeyCreate(
            name="bounded-inference",
            scope=[PermissionScope.INFERENCE],
            allowed_model_names=["small"],
            expires_in=1800,
        ),
    )
    assert captured["created"].scope == [PermissionScope.INFERENCE]
    assert captured["created"].allowed_model_names == ["small"]
    assert captured["created"].expires_at <= caller.expires_at


@pytest.mark.asyncio
@pytest.mark.parametrize("target_models", [None, [], ["small", "large"], ["large"]])
async def test_legacy_model_restricted_key_cannot_create_wider_inference_key(
    monkeypatch, target_models
):
    caller = _api_key(
        key_id=4,
        scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch)

    with pytest.raises(ForbiddenException):
        await api_keys.create_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            key_in=ApiKeyCreate(
                name="wider-models",
                scope=[PermissionScope.INFERENCE],
                allowed_model_names=target_models,
            ),
        )
    assert "created" not in captured


@pytest.mark.asyncio
async def test_legacy_model_restricted_key_can_create_subset_inference_key(monkeypatch):
    caller = _api_key(
        key_id=5,
        scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        allowed_model_names=["small", "medium"],
    )
    captured = _stub_create_and_update(monkeypatch)

    await api_keys.create_api_key(
        request=_request(caller),
        session=object(),
        ctx=_ctx(),
        key_in=ApiKeyCreate(
            name="subset-models",
            scope=[PermissionScope.INFERENCE],
            allowed_model_names=["small"],
        ),
    )
    assert captured["created"].allowed_model_names == ["small"]


@pytest.mark.asyncio
async def test_management_only_key_cannot_widen_own_scope_via_update(monkeypatch):
    caller = _api_key(key_id=30, scope=[PermissionScope.MANAGEMENT])
    captured = _stub_create_and_update(monkeypatch, existing_key=caller)

    with pytest.raises(ForbiddenException):
        await api_keys.update_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            id=30,
            key_in=ApiKeyUpdate(scope=[PermissionScope.ALL]),
        )
    assert "updated" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize("new_models", [None, [], ["small", "large"], ["large"]])
async def test_management_only_key_cannot_widen_inference_key_models(
    monkeypatch, new_models
):
    caller = _api_key(key_id=31, scope=[PermissionScope.MANAGEMENT])
    target = _api_key(
        key_id=32,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=target)

    with pytest.raises(ForbiddenException):
        await api_keys.update_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            id=32,
            key_in=ApiKeyUpdate(allowed_model_names=new_models),
        )
    assert "updated" not in captured


@pytest.mark.asyncio
async def test_management_only_key_can_narrow_inference_key_models_and_edit_desc(
    monkeypatch,
):
    caller = _api_key(key_id=33, scope=[PermissionScope.MANAGEMENT])
    target = _api_key(
        key_id=34,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=["small", "medium"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=target)

    await api_keys.update_api_key(
        request=_request(caller),
        session=object(),
        ctx=_ctx(),
        id=34,
        key_in=ApiKeyUpdate(allowed_model_names=["small"], description="narrowed"),
    )
    assert captured["updated"] == {
        "allowed_model_names": ["small"],
        "description": "narrowed",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("new_models", [None, [], ["small", "large"]])
async def test_legacy_model_restricted_key_cannot_remove_own_model_limit(
    monkeypatch, new_models
):
    caller = _api_key(
        key_id=35,
        scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=caller)

    with pytest.raises(ForbiddenException):
        await api_keys.update_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            id=35,
            key_in=ApiKeyUpdate(allowed_model_names=new_models),
        )
    assert "updated" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target_expiry",
    [None, datetime.now(timezone.utc) + timedelta(seconds=7200)],
)
async def test_expiring_key_cannot_modify_capabilities_of_longer_lived_key(
    monkeypatch, target_expiry
):
    caller = _api_key(
        key_id=36,
        scope=[PermissionScope.ALL],
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=3600),
    )
    target = _api_key(
        key_id=37,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=["small"],
        expires_at=target_expiry,
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=target)

    with pytest.raises(ForbiddenException):
        await api_keys.update_api_key(
            request=_request(caller),
            session=object(),
            ctx=_ctx(),
            id=37,
            key_in=ApiKeyUpdate(scope=[PermissionScope.ALL], allowed_model_names=None),
        )
    assert "updated" not in captured

    # Non-capability metadata updates remain allowed.
    await api_keys.update_api_key(
        request=_request(caller),
        session=object(),
        ctx=_ctx(),
        id=37,
        key_in=ApiKeyUpdate(description="annotated"),
    )
    assert captured["updated"] == {"description": "annotated"}


@pytest.mark.asyncio
async def test_unrestricted_wildcard_key_can_manage_org_keys(monkeypatch):
    caller = _api_key(key_id=38, user_id=1, scope=[PermissionScope.ALL])
    target = _api_key(
        key_id=39,
        user_id=2,
        owner_principal_id=10,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=target)

    await api_keys.update_api_key(
        request=_request(caller),
        session=object(),
        ctx=_ctx(user_id=1, org_role=OrgRole.OWNER),
        id=39,
        key_in=ApiKeyUpdate(allowed_model_names=["small", "large"]),
    )
    assert captured["updated"] == {"allowed_model_names": ["small", "large"]}


@pytest.mark.asyncio
async def test_full_payload_put_echoing_unchanged_capabilities_succeeds(monkeypatch):
    # Expiring key editing only description on a permanent key while echoing
    # unchanged scope and allowed_model_names (None vs [] equivalent).
    caller = _api_key(
        key_id=40,
        scope=[PermissionScope.ALL],
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=3600),
    )
    target = _api_key(
        key_id=41,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=None,
        expires_at=None,
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=target)

    await api_keys.update_api_key(
        request=_request(caller),
        session=object(),
        ctx=_ctx(),
        id=41,
        key_in=ApiKeyUpdate(
            description="full-put-desc",
            scope=[PermissionScope.INFERENCE],
            allowed_model_names=[],
        ),
    )
    assert captured["updated"]["description"] == "full-put-desc"

    # Management-only key narrowing allowed_model_names via a full PUT that
    # echoes the target key's existing inference scope.
    mgmt_caller = _api_key(key_id=42, scope=[PermissionScope.MANAGEMENT])
    restricted_target = _api_key(
        key_id=43,
        scope=[PermissionScope.INFERENCE],
        allowed_model_names=["small", "medium"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=restricted_target)

    await api_keys.update_api_key(
        request=_request(mgmt_caller),
        session=object(),
        ctx=_ctx(),
        id=43,
        key_in=ApiKeyUpdate(
            description="narrowed-via-full-put",
            scope=[PermissionScope.INFERENCE],
            allowed_model_names=["small"],
        ),
    )
    assert captured["updated"]["allowed_model_names"] == ["small"]

    # Session caller editing only description on a legacy management+models key
    # while echoing the unchanged legacy fields.
    legacy = _api_key(
        key_id=44,
        scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
        allowed_model_names=["small"],
    )
    captured = _stub_create_and_update(monkeypatch, existing_key=legacy)

    await api_keys.update_api_key(
        request=_request(),
        session=object(),
        ctx=_ctx(),
        id=44,
        key_in=ApiKeyUpdate(
            description="legacy-full-put",
            scope=[PermissionScope.MANAGEMENT, PermissionScope.INFERENCE],
            allowed_model_names=["small"],
        ),
    )
    assert captured["updated"]["description"] == "legacy-full-put"
