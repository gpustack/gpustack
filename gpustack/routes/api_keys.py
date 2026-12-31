import asyncio
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Set
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import selectinload
from sqlmodel import select

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    ForbiddenException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
)
from gpustack.security import (
    API_KEY_PREFIX,
    generate_access_key,
    generate_secret_key,
    get_secret_hash,
    get_key_pair,
    new_secret_key_digest,
)
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.schemas.api_keys import (
    ApiKey,
    ApiKeyCreate,
    ApiKeyListParams,
    ApiKeyPublic,
    ApiKeysPublic,
    ApiKeyUpdate,
    PermissionScope,
)
from gpustack.schemas.principals import (
    OrgRole,
    PrincipalType,
    REQUEST_PRIORITY_BASELINE,
    RequestPriorityPolicyEnum,
    class_within_ceiling,
    key_class_selection_allowed,
    resolve_request_priority,
)
from gpustack.schemas.request_priority_classes import (
    RequestPriorityClass,
    lock_request_priority_class,
)
from gpustack.schemas.users import User
from gpustack.server.services import APIKeyService, DeletedApiKeyService
from gpustack.utils.api_keys import get_masked_api_key_value

router = APIRouter()


def _normalize_scopes(scopes: Optional[Iterable[PermissionScope]]) -> Set[str]:
    if not scopes:
        return set()
    return {s.value if isinstance(s, PermissionScope) else str(s) for s in scopes}


def _normalize_allowed_models(
    allowed_model_names: Optional[List[str]],
) -> Optional[Set[str]]:
    return set(allowed_model_names) if allowed_model_names else None


def _has_management_scope(scopes: Optional[Iterable[PermissionScope]]) -> bool:
    normalized = _normalize_scopes(scopes)
    return (
        PermissionScope.ALL.value in normalized
        or PermissionScope.MANAGEMENT.value in normalized
    )


def _has_inference_scope(scopes: Optional[Iterable[PermissionScope]]) -> bool:
    normalized = _normalize_scopes(scopes)
    return (
        PermissionScope.ALL.value in normalized
        or PermissionScope.INFERENCE.value in normalized
    )


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_scope_and_allowed_models(
    scope: Optional[Iterable[PermissionScope]],
    allowed_model_names: Optional[List[str]],
) -> None:
    """Reject keys that combine management/wildcard scope with model restrictions.

    A key with management access can administer platform resources and API keys,
    so pairing it with an ``allowed_model_names`` allowlist is contradictory.
    Model-restricted keys must use the ``inference`` scope only.
    """
    if _has_management_scope(scope) and allowed_model_names:
        raise InvalidException(
            message=(
                "API keys with management or wildcard ('*') scope cannot set "
                "allowed_model_names; use the 'inference' scope for "
                "model-restricted keys."
            )
        )


def _ensure_scope_within_caller(
    caller_key: ApiKey,
    target_scope: Optional[Iterable[PermissionScope]],
) -> None:
    caller_scopes = _normalize_scopes(caller_key.scope)
    if PermissionScope.ALL.value in caller_scopes:
        return
    requested_scopes = _normalize_scopes(target_scope)
    if PermissionScope.ALL.value in requested_scopes or not (
        requested_scopes <= caller_scopes
    ):
        raise ForbiddenException(message="API key cannot grant scopes beyond its own.")


def _ensure_allowed_models_within_caller(
    caller_key: ApiKey,
    resulting_scope: Optional[Iterable[PermissionScope]],
    target_allowed_models: Optional[List[str]],
    *,
    existing_allowed_models: Optional[List[str]] = None,
    is_update: bool = False,
) -> None:
    if not _has_inference_scope(resulting_scope):
        return

    target_models = _normalize_allowed_models(target_allowed_models)
    caller_models = _normalize_allowed_models(caller_key.allowed_model_names)

    if not _has_inference_scope(caller_key.scope):
        if not is_update:
            raise ForbiddenException(
                message="API key without inference scope cannot grant model access."
            )
        existing_models = _normalize_allowed_models(existing_allowed_models)
        if existing_models is not None and (
            target_models is None or not (target_models <= existing_models)
        ):
            raise ForbiddenException(
                message=(
                    "API key without inference scope cannot widen "
                    "allowed_model_names."
                )
            )
        return

    if caller_models is not None and (
        target_models is None or not (target_models <= caller_models)
    ):
        raise ForbiddenException(
            message=(
                "API key cannot grant model access beyond its own "
                "allowed_model_names."
            )
        )


def _ensure_caller_key_can_create(
    caller_key: ApiKey,
    key_in: ApiKeyCreate,
    expires_at: Optional[datetime],
) -> None:
    """Enforce that an API-key caller cannot mint a key beyond its own bounds."""
    _ensure_scope_within_caller(caller_key, key_in.scope)
    _ensure_allowed_models_within_caller(
        caller_key,
        key_in.scope,
        key_in.allowed_model_names,
        is_update=False,
    )
    if caller_key.expires_at is not None:
        caller_expiry = _as_utc(caller_key.expires_at)
        if expires_at is None or _as_utc(expires_at) > caller_expiry:
            raise ForbiddenException(
                message=(
                    "API key cannot create a key that expires later than "
                    "or outlives itself."
                )
            )


def _ensure_caller_key_can_update(
    caller_key: ApiKey,
    target_key: ApiKey,
    resulting_scope: Optional[Iterable[PermissionScope]],
    resulting_allowed_models: Optional[List[str]],
    *,
    scope_changed: bool,
    models_changed: bool,
    mutating_capabilities: bool,
) -> None:
    """Enforce that an API-key caller cannot widen any key beyond its own bounds."""
    if mutating_capabilities and caller_key.expires_at is not None:
        caller_expiry = _as_utc(caller_key.expires_at)
        if (
            target_key.expires_at is None
            or _as_utc(target_key.expires_at) > caller_expiry
        ):
            raise ForbiddenException(
                message=(
                    "API key cannot modify permissions of a key that outlives "
                    "itself."
                )
            )
    if scope_changed:
        _ensure_scope_within_caller(caller_key, resulting_scope)
    if models_changed or scope_changed:
        _ensure_allowed_models_within_caller(
            caller_key,
            resulting_scope,
            resulting_allowed_models,
            existing_allowed_models=target_key.allowed_model_names,
            is_update=True,
        )


async def _lookup_class_value(session, class_id: Optional[int]) -> Optional[int]:
    if class_id is None:
        return None
    cls = await RequestPriorityClass.one_by_id(session, class_id)
    return cls.value if cls is not None else None


async def _resolve_caller_priority_ceiling(
    session,
    caller_user: User,
    caller_key: ApiKey,
) -> Optional[int]:
    """Return the calling API key's effective priority ceiling, or None if uncapped.

    Matches ``resolve_request_priority``:
    - ``FIXED`` ignores the key's class at runtime, so the key is not capped
      below its owner.
    - An explicit ``caller_key.request_priority_class_id`` caps the key at that
      class, further bounded by ``caller_user``'s current class when lower.
    - Under ``CEILING``, a key with ``request_priority_class_id=None`` runs at
      ``min(REQUEST_PRIORITY_BASELINE, owner_class_value)`` when the owner has
      a class.
    - Under ``DECREASE_ONLY`` with ``request_priority_class_id=None``, the key
      has no extra key-level cap beyond its owner's grant.
    """
    policy = (
        caller_user.request_priority_policy
        or RequestPriorityPolicyEnum.DECREASE_ONLY.value
    )
    if policy == RequestPriorityPolicyEnum.FIXED.value:
        return None

    owner_val = await _lookup_class_value(
        session, caller_user.request_priority_class_id
    )
    if caller_key.request_priority_class_id is not None:
        key_val = await _lookup_class_value(
            session, caller_key.request_priority_class_id
        )
        if key_val is None:
            raise ForbiddenException(
                message="Calling API key request priority class is unavailable."
            )
        return min(key_val, owner_val) if owner_val is not None else key_val

    if (
        policy == RequestPriorityPolicyEnum.CEILING.value
        and caller_user.request_priority_class_id is not None
    ):
        if owner_val is None:
            raise ForbiddenException(
                message="Calling user request priority class is unavailable."
            )
        if owner_val > REQUEST_PRIORITY_BASELINE:
            return resolve_request_priority(None, owner_val, policy)

    return None


def _ensure_null_target_class_within_ceiling(
    caller_ceiling: int,
    target_policy: str,
    target_owner_val: Optional[int],
) -> None:
    if target_policy == RequestPriorityPolicyEnum.CEILING.value:
        effective = resolve_request_priority(None, target_owner_val, target_policy)
        target_val = effective if effective is not None else REQUEST_PRIORITY_BASELINE
        if not class_within_ceiling(target_val, caller_ceiling):
            raise ForbiddenException(
                message=(
                    "API key cannot create or modify a key whose priority "
                    f"({target_val}) exceeds its own ceiling ({caller_ceiling})."
                )
            )
        return
    if target_policy == RequestPriorityPolicyEnum.FIXED.value:
        if target_owner_val is not None and not class_within_ceiling(
            target_owner_val, caller_ceiling
        ):
            raise ForbiddenException(
                message=(
                    "API key cannot modify permissions of a key whose priority "
                    f"({target_owner_val}) exceeds its own ceiling "
                    f"({caller_ceiling})."
                )
            )
        return
    raise ForbiddenException(
        message=(
            "API key with a priority ceiling cannot create or modify a key "
            "that inherits its owner's request priority class."
        )
    )


async def _ensure_caller_key_class_within_ceiling(
    session,
    caller_user: User,
    caller_key: ApiKey,
    target_owner: Optional[User],
    target_class_id: Optional[int],
    *,
    priority_changed: bool = True,
) -> None:
    """Enforce that a priority-capped API key cannot grant or widen a higher-priority key."""
    caller_ceiling = await _resolve_caller_priority_ceiling(
        session, caller_user, caller_key
    )
    if caller_ceiling is None:
        return

    target_policy = (
        target_owner.request_priority_policy if target_owner else None
    ) or RequestPriorityPolicyEnum.DECREASE_ONLY.value
    target_owner_val = await _lookup_class_value(
        session,
        target_owner.request_priority_class_id if target_owner is not None else None,
    )

    if target_class_id is None:
        _ensure_null_target_class_within_ceiling(
            caller_ceiling, target_policy, target_owner_val
        )
        return

    target_key_val = await _lookup_class_value(session, target_class_id)
    if target_key_val is None:
        raise ForbiddenException(
            message="Target API key request priority class is unavailable."
        )

    if priority_changed:
        target_val = target_key_val
    else:
        effective = resolve_request_priority(
            target_key_val, target_owner_val, target_policy
        )
        target_val = effective if effective is not None else target_key_val

    if not class_within_ceiling(target_val, caller_ceiling):
        raise ForbiddenException(
            message=(
                "API key cannot grant or modify permissions for a key with "
                f"priority ({target_val}) above its own ceiling ({caller_ceiling})."
            )
        )


def _is_system_owned(api_key: ApiKey) -> bool:
    """API keys whose owner is a SYSTEM principal (workers, cluster
    sync, etc.).

    Filters by the owner's ``kind`` rather than the api_key name
    because not every system-managed key follows the ``system/``
    naming scheme (``Legacy Cluster Token``, ``Default Cluster Token``,
    …). Requires ``selectinload(ApiKey.user)`` on the query feeding
    this so the relationship is hydrated before access.
    """
    return bool(api_key.user and api_key.user.kind == PrincipalType.SYSTEM)


def _api_key_to_public(
    api_key: ApiKey, value: str = None, user_name: str = None
) -> ApiKeyPublic:
    """Convert an ApiKey object to an ApiKeyPublic object."""
    return ApiKeyPublic(
        name=api_key.name,
        description=api_key.description,
        id=api_key.id,
        user_name=user_name or api_key.user_name,
        value=value,
        masked_value=get_masked_api_key_value(api_key.access_key, api_key.is_custom),
        owner_principal_id=api_key.owner_principal_id,
        request_priority_class_id=api_key.request_priority_class_id,
        created_at=api_key.created_at,
        updated_at=api_key.updated_at,
        expires_at=api_key.expires_at,
        allowed_model_names=api_key.allowed_model_names,
        is_custom=api_key.is_custom,
        scope=api_key.scope,
    )


async def ensure_key_class_allowed(
    session, owner: User, class_id: Optional[int]
) -> Optional[int]:
    """The class a key of ``owner`` may run as, checked against the owner's grant.

    ``None`` inherits, and needs no check. Whoever edits the key -- its
    owner, an administrator -- may name one only under a policy that leaves
    a choice, and only at or below the owner's own class: the grant is of a
    place in a queue, and a key is not where it gets raised. An
    administrator who wants a key higher raises the user; and the bound
    holds at run time too, so a key written above it by an earlier build
    runs at the user's class (see ``resolve_request_priority``).
    """
    if class_id is None:
        return None
    # Locked, so a deletion of the class in flight either completes first --
    # and the class is not found -- or waits for this grant to be written.
    cls = await lock_request_priority_class(session, class_id)
    if cls is None:
        raise InvalidException(message="Request priority class not found")
    if owner is None:
        # A key whose owner is gone has no grant to be held to, and so no
        # class to run as: the request is refused rather than failing.
        raise ForbiddenException(
            message="This API key has no owner, so no request priority class "
            "can be named for it."
        )
    if not key_class_selection_allowed(owner.request_priority_policy):
        raise ForbiddenException(
            message=(
                "Your request priority is fixed by the administrator; an API key "
                "cannot choose a class of its own."
            )
        )
    owner_class = (
        await RequestPriorityClass.one_by_id(session, owner.request_priority_class_id)
        if owner.request_priority_class_id is not None
        else None
    )
    if owner_class is None or not class_within_ceiling(cls.value, owner_class.value):
        ceiling = (
            f"'{owner_class.name}' ({owner_class.value})" if owner_class else "none"
        )
        raise ForbiddenException(
            message=(
                f"Request priority class '{cls.name}' ({cls.value}) is above your "
                f"priority class {ceiling}."
            )
        )
    return class_id


def _is_hidden_api_key(api_key: ApiKey) -> bool:
    return _is_system_owned(api_key)


def _can_manage_org_api_keys(ctx) -> bool:
    if ctx.user.is_admin:
        return True
    return ctx.current_principal_id is not None and ctx.org_role == OrgRole.OWNER


def _api_key_list_fields(ctx, user_id: Optional[str]) -> dict:
    """Build list filters for the caller's API key management scope.

    Org owners manage all API keys in the current Org. Regular members only
    manage their own keys in that Org. Platform admins keep the historical
    cross-org behavior: no org context lists their own keys unless user_id is
    supplied, with "*" meaning all users.
    """
    user = ctx.user
    fields = {}
    if ctx.current_principal_id is not None:
        fields["owner_principal_id"] = ctx.current_principal_id

    if _can_manage_org_api_keys(ctx):
        if user_id is None:
            if user.is_admin and ctx.current_principal_id is None:
                fields["user_id"] = user.id
            return fields
        if user_id == "*":
            return fields
        try:
            fields["user_id"] = int(user_id)
        except ValueError:
            raise InvalidException(message="user_id must be an integer or '*'")
        return fields

    fields["user_id"] = user.id
    return fields


@router.get("", response_model=ApiKeysPublic)
async def get_api_keys(
    ctx: TenantContextDep,
    params: ApiKeyListParams = Depends(),
    user_id: Optional[str] = Query(
        None, description="Filter by user_id. Admin can use '*' to list all users."
    ),
    search: str = None,
):
    fields = _api_key_list_fields(ctx, user_id)

    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    # Hide system-owned keys (workers, cluster sync, legacy/default
    # cluster tokens). The set isn't covered by a clean name prefix —
    # entries like "Default Cluster Token" / "Legacy Cluster Token"
    # exist alongside the "system/..." names — so we filter by the
    # owning principal's kind, which catches every variant.
    extra_conditions = [
        ApiKey.user_id.notin_(select(User.id).where(User.kind == PrincipalType.SYSTEM)),
    ]

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                ApiKey,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                visibility_filter=lambda api_key: not _is_hidden_api_key(api_key),
                options=[selectinload(ApiKey.user)],
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        result = await ApiKey.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            order_by=params.order_by,
            options=[selectinload(ApiKey.user)],
        )

        # Convert ApiKey to ApiKeyPublic
        items = [_api_key_to_public(item) for item in result.items]
        result.items = items
    return result


@router.post("", response_model=ApiKeyPublic)
async def create_api_key(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    key_in: ApiKeyCreate,
):
    user = ctx.user
    current = datetime.now(timezone.utc)
    expires_at = None
    if key_in.expires_in and key_in.expires_in > 0:
        expires_at = current + timedelta(seconds=key_in.expires_in)

    caller_key: Optional[ApiKey] = getattr(request.state, "api_key", None)
    if caller_key is not None:
        _ensure_caller_key_can_create(caller_key, key_in, expires_at)
    _validate_scope_and_allowed_models(key_in.scope, key_in.allowed_model_names)

    # Admin "All" mode (no Org context) creates an untenant-pinned key:
    # ``owner_principal_id`` stays NULL so ``_resolve_requested_principal_id``
    # falls through to user-based resolution on each request and admin
    # gets the same cross-principal ``bypass_tenant_filter`` reach as
    # their cookie session. For every other caller — Org act-as, Org
    # member, personal scope — ``current_principal_id`` is already
    # non-NULL by ``_resolve_requested_principal_id`` design and pins
    # the key to that principal.
    target_org_id = ctx.current_principal_id
    fields = {
        "user_id": user.id,
        "owner_principal_id": target_org_id,
        "name": key_in.name,
    }
    existing = await ApiKey.one_by_fields(session, fields)
    if existing:
        raise AlreadyExistsException(
            message=f"API key with name '{key_in.name}' already exists."
        )

    if key_in.custom is None:
        access_key, secret_key = generate_access_key(), generate_secret_key()
    else:
        access_key, secret_key = get_key_pair(key_in.custom)
        existing_key = await ApiKey.one_by_field(
            session=session, field="access_key", value=access_key
        )
        if existing_key:
            expired = (
                existing_key.expires_at is not None
                and existing_key.expires_at <= datetime.now(timezone.utc)
            )
            message = (
                "Custom API Key duplicate with existing key "
                f"{existing_key.name} (id: {existing_key.id}, expired: {expired})"
            )
            raise AlreadyExistsException(message=message)

    class_id = await ensure_key_class_allowed(
        session, user, key_in.request_priority_class_id
    )
    if caller_key is not None:
        await _ensure_caller_key_class_within_ceiling(
            session,
            user,
            caller_key,
            user,
            class_id,
            priority_changed=True,
        )
    hashed_secret_key = await asyncio.to_thread(get_secret_hash, secret_key)
    try:
        api_key = ApiKey(
            name=key_in.name,
            description=key_in.description,
            user_id=user.id,
            owner_principal_id=target_org_id,
            access_key=access_key,
            hashed_secret_key=hashed_secret_key,
            # None whenever the eligibility test refuses -- for a custom key,
            # that is what ``GATEWAY_AUTH_ALLOW_CUSTOM_KEYS`` decides. A key
            # created while the switch was off is not stranded: it has no
            # digest, so the first authentication after the switch is turned
            # back on backfills one, the same as a key predating the column.
            secret_key_digest=new_secret_key_digest(
                secret_key=secret_key,
                is_custom=key_in.custom is not None,
                access_key=access_key,
            ),
            expires_at=expires_at,
            allowed_model_names=key_in.allowed_model_names,
            is_custom=key_in.custom is not None,
            scope=key_in.scope,
            request_priority_class_id=class_id,
        )
        api_key = await ApiKey.create(session, api_key)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to create api key: {e}")

    value = (
        key_in.custom
        if key_in.custom
        else f"{API_KEY_PREFIX}_{access_key}_{secret_key}"
    )
    return _api_key_to_public(api_key, value=value, user_name=user.name)


def _api_key_in_scope(api_key: ApiKey, ctx) -> bool:
    """An api_key is in the caller's scope if the caller is its owner, or a
    platform/org admin acting either across all orgs or in the key's org.
    """
    user = ctx.user
    if api_key.user_id == user.id and (
        ctx.current_principal_id is None
        or api_key.owner_principal_id == ctx.current_principal_id
    ):
        return True
    if user.is_admin and (
        ctx.current_principal_id is None
        or api_key.owner_principal_id == ctx.current_principal_id
    ):
        return True
    if (
        ctx.current_principal_id is not None
        and ctx.org_role == OrgRole.OWNER
        and api_key.owner_principal_id == ctx.current_principal_id
    ):
        return True
    return False


@router.delete("/{id}")
async def delete_api_key(session: SessionDep, ctx: TenantContextDep, id: int):
    api_key = await ApiKey.one_by_id(session, id)
    if not api_key or not _api_key_in_scope(api_key, ctx):
        raise NotFoundException(message="Api key not found")

    try:
        # The tombstone is written first and left uncommitted; the delete
        # below commits both. A key is never removed without its identity
        # being kept for the usage reports still in flight, nor kept for a
        # key that is still there.
        await DeletedApiKeyService(session).record([api_key])
        await APIKeyService(session).delete(api_key)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to delete api key: {e}")


@router.put("/{id}", response_model=ApiKeyPublic)
async def update_api_key(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    key_in: ApiKeyUpdate,
):
    api_key = await ApiKey.one_by_id(session, id, options=[selectinload(ApiKey.user)])
    user_name = api_key.user.name if api_key and api_key.user else None
    if not api_key or not _api_key_in_scope(api_key, ctx):
        raise NotFoundException(message="Api key not found")
    source = key_in.model_dump(exclude_unset=True)
    resulting_scope = source.get("scope", api_key.scope)
    resulting_allowed_models = (
        source["allowed_model_names"]
        if "allowed_model_names" in source
        else api_key.allowed_model_names
    )
    resulting_class_id = (
        source["request_priority_class_id"]
        if "request_priority_class_id" in source
        else api_key.request_priority_class_id
    )

    scope_changed = "scope" in source and _normalize_scopes(
        source["scope"]
    ) != _normalize_scopes(api_key.scope)
    models_changed = "allowed_model_names" in source and _normalize_allowed_models(
        source["allowed_model_names"]
    ) != _normalize_allowed_models(api_key.allowed_model_names)
    priority_changed = (
        "request_priority_class_id" in source
        and source["request_priority_class_id"] != api_key.request_priority_class_id
    )
    mutating_capabilities = scope_changed or models_changed or priority_changed

    caller_key: Optional[ApiKey] = getattr(request.state, "api_key", None)
    if caller_key is not None:
        _ensure_caller_key_can_update(
            caller_key,
            api_key,
            resulting_scope,
            resulting_allowed_models,
            scope_changed=scope_changed,
            models_changed=models_changed,
            mutating_capabilities=mutating_capabilities,
        )
    if scope_changed or models_changed:
        _validate_scope_and_allowed_models(resulting_scope, resulting_allowed_models)

    # Whoever edits the key, the owner's grant is the ceiling (see
    # ``ensure_key_class_allowed``).
    if "request_priority_class_id" in source:
        source["request_priority_class_id"] = await ensure_key_class_allowed(
            session, api_key.user, source["request_priority_class_id"]
        )
        resulting_class_id = source["request_priority_class_id"]
    if caller_key is not None and mutating_capabilities:
        await _ensure_caller_key_class_within_ceiling(
            session,
            ctx.user,
            caller_key,
            api_key.user,
            resulting_class_id,
            priority_changed=priority_changed,
        )
    try:
        await APIKeyService(session).update(
            api_key=api_key,
            source=source,
        )
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update api key: {e}")
    return _api_key_to_public(api_key, user_name=user_name)
