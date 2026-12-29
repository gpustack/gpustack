from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import aliased
from sqlmodel import select

from gpustack.api.exceptions import (
    AlreadyExistsException,
    ForbiddenException,
    HTTPException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
    ConflictException,
)
from gpustack.schemas.organizations import OrganizationPublic
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    RequestPriorityPolicyEnum,
    get_platform_principal_id,
)
from gpustack.schemas.request_priority_classes import (
    lock_request_priority_class,
    RequestPriorityClass,
    default_request_priority_class,
)
from gpustack.server.db import async_session
from gpustack.server.deps import CurrentUserDep, SessionDep, TenantContextDep
from gpustack.schemas.users import (
    AuthProviderEnum,
    User,
    UserActivationUpdate,
    UserCreate,
    UserListParams,
    UserUpdate,
    UserPublic,
    UsersPublic,
    UserSelfUpdate,
)
from gpustack.server.passwords import (
    clear_password,
    is_password_change_required,
    password_change_required_map,
    set_password,
)
from gpustack.server.services import UserService

router = APIRouter()


async def _to_user_public(session, user: User) -> UserPublic:
    # ``require_password_change`` lives on the ``user_passwords`` row,
    # not on the Principal — hydrate it here so the wire response
    # reflects the actual force-change state.
    result = UserPublic.model_validate(user)
    result.require_password_change = await is_password_change_required(session, user.id)
    await _fill_request_priority_class(session, [result])
    return result


async def _to_users_public(session, page) -> UsersPublic:
    flag_map = await password_change_required_map(session, [u.id for u in page.items])
    items = []
    for u in page.items:
        item = UserPublic.model_validate(u)
        item.require_password_change = flag_map.get(u.id, False)
        items.append(item)
    await _fill_request_priority_class(session, items)
    return UsersPublic(items=items, pagination=page.pagination)


async def _fill_request_priority_class(session, users: List[UserPublic]) -> None:
    """Name and value of each user's class, for display beside its id."""
    classes = await RequestPriorityClass.all_by_fields(session)
    by_id = {row.id: row for row in classes}
    for user in users:
        row = by_id.get(user.request_priority_class_id)
        user.request_priority_class_name = row.name if row else None
        user.request_priority = row.value if row else None


async def _checked_class_id(session, class_id: Optional[int]) -> Optional[int]:
    """The id as given, once the class is known to exist."""
    if (
        class_id is not None
        and await lock_request_priority_class(session, class_id) is None
    ):
        raise InvalidException(message="Request priority class not found")
    return class_id


async def _default_request_priority_class_id(session) -> Optional[int]:
    """The class a new user is given: the default, ``baseline`` until an
    administrator makes another one it."""
    default = await default_request_priority_class(session)
    return default.id if default else None


class UserMembership(BaseModel):
    organization: OrganizationPublic
    role: OrgRole

    model_config = {"from_attributes": True}


@router.get("", response_model=UsersPublic)
async def get_users(
    params: UserListParams = Depends(),
    search: str = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search, "display_name": search}

    if params.watch:
        return StreamingResponse(
            User.streaming(fuzzy_fields=fuzzy_fields),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        page = await User.paginated_by_query(
            session=session,
            fuzzy_fields=fuzzy_fields,
            page=params.page,
            per_page=params.perPage,
            fields={
                "kind": PrincipalType.USER,
                "deleted_at": None,
            },
            order_by=params.order_by,
        )
        return await _to_users_public(session, page)


@router.get("/{id}", response_model=UserPublic)
async def get_user(session: SessionDep, id: int):
    user = await User.one_by_id(session, id)
    if not user:
        raise NotFoundException(message="User not found")
    return await _to_user_public(session, user)


@router.get("/{id}/memberships", response_model=List[UserMembership])
async def list_user_memberships(session: SessionDep, id: int):
    """Admin-only: list the Orgs a user belongs to.

    Only ORG-kind principals are returned — the user's own
    USER-principal is intrinsic to them, not a "membership" anyone
    grants or revokes.
    """
    user = await User.one_by_id(session, id)
    if not user:
        raise NotFoundException(message="User not found")

    stmt = (
        select(PrincipalMembership, Principal)
        .join(
            Principal,
            Principal.id == PrincipalMembership.parent_principal_id,
        )
        .where(
            PrincipalMembership.member_principal_id == user.id,
            PrincipalMembership.deleted_at.is_(None),
            Principal.kind == PrincipalType.ORG,
            Principal.deleted_at.is_(None),
        )
    )
    rows = (await session.exec(stmt)).all()
    return [
        UserMembership(
            organization=OrganizationPublic.from_principal(org),
            role=membership.role or OrgRole.MEMBER,
        )
        for membership, org in rows
    ]


@router.post("", response_model=UserPublic)
async def create_user(session: SessionDep, user_in: UserCreate):
    # USER has its own name namespace (see partitioning rationale on
    # ``Principal.name``); a same-named ORG / SYSTEM / GROUP lives in a
    # separate partition and does not block USER creation.
    existing = (
        await session.exec(
            select(Principal).where(
                Principal.name == user_in.username,
                Principal.kind == PrincipalType.USER,
                Principal.deleted_at.is_(None),
            )
        )
    ).first()
    if existing:
        raise AlreadyExistsException(
            message=f"User with name '{user_in.username}' already exists."
        )

    # A local password on a non-Local user is a /login bypass around
    # the IdP — ``authenticate_user`` only checks the password hash.
    source = user_in.source if user_in.source is not None else AuthProviderEnum.Local
    if source == AuthProviderEnum.Local and not user_in.password:
        raise InvalidException(message="Password is required for Local users.")
    if source != AuthProviderEnum.Local and user_in.password:
        raise InvalidException(message=f"Password must not be set for {source} users.")
    if source != AuthProviderEnum.Local and user_in.require_password_change:
        raise InvalidException(
            message=f"require_password_change is not applicable to {source} users."
        )

    # A user starts at the baseline unless the administrator names a class;
    # one named has to exist, or every later read of it would come up empty.
    class_id = await _checked_class_id(session, user_in.request_priority_class_id)
    if class_id is None:
        class_id = await _default_request_priority_class_id(session)
    try:
        to_create = User(
            name=user_in.username,
            display_name=user_in.full_name,
            is_admin=user_in.is_admin,
            is_active=user_in.is_active,
            source=source,
            request_priority_class_id=class_id,
            request_priority_policy=user_in.request_priority_policy.value,
        )
        # Admin additionally joins the platform Org as OWNER; regular
        # users do NOT auto-join — admin can add them later if shared
        # workspace access is needed.
        user = await User.create(session, to_create, auto_commit=False)
        if user_in.password:
            await set_password(
                session,
                user.id,
                user_in.password,
                require_password_change=user_in.require_password_change,
                auto_commit=False,
            )
        if user.is_admin:
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            platform_id = await get_platform_principal_id(session)
            session.add(
                PrincipalMembership(
                    parent_principal_id=platform_id,
                    member_principal_id=user.id,
                    role=OrgRole.OWNER,
                    created_at=now,
                    updated_at=now,
                )
            )

        await session.commit()
        await session.refresh(user)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to create user: {e}")

    return await _to_user_public(session, user)


@router.put("/{id}", response_model=UserPublic)
async def update_user(session: SessionDep, id: int, user_in: UserUpdate):
    user = await User.one_by_id(session, id)
    if not user:
        raise NotFoundException(message="User not found")

    if (
        user.is_active
        and user_in.is_active is False
        and await is_only_admin_user(session, user)
    ):
        raise ConflictException(message="Cannot deactivate the only admin user")

    # Authentication-source switch (Local ↔ OIDC / SAML / CAS / …).
    # An omitted ``source`` means "leave as-is" — see the override on
    # :class:`UserUpdate.source`. When the caller does change it, the
    # switch is a sensitive linking operation: it rewires how the
    # user logs in, so the credential side (password row) must move
    # in lockstep with the source column.
    new_source = user_in.source or user.source
    is_switching = new_source != user.source

    # Same /login-bypass guard as in :func:`create_user`, but keyed
    # off the *resulting* source so a Local → SSO switch in the same
    # PUT can't smuggle a leftover password through.
    if new_source != AuthProviderEnum.Local and user_in.password:
        raise InvalidException(
            message=f"Password must not be set for {new_source} users."
        )
    if new_source != AuthProviderEnum.Local and user_in.require_password_change:
        raise InvalidException(
            message=f"require_password_change is not applicable to {new_source} users."
        )
    # SSO → Local needs a fresh credential in the same request:
    # there's no password row to fall back on, and leaving the account
    # password-less would lock the user out of /login.
    if is_switching and new_source == AuthProviderEnum.Local and not user_in.password:
        raise InvalidException(
            message=("Password is required when switching a user's source to Local.")
        )

    # Checked before the transaction wrapper below: a class that does not
    # exist is the client's to put right, not a failed update.
    sets_class = "request_priority_class_id" in user_in.model_fields_set
    checked_class = (
        await _checked_class_id(session, user_in.request_priority_class_id)
        if sets_class
        else None
    )
    try:
        # ``exclude_unset=True`` so only the fields the client
        # actually sent get written — a partial PUT that omits e.g.
        # ``is_admin`` must not silently reset it to the schema
        # default (``False``, i.e. demote the user). Wire-level
        # ``username`` / ``full_name`` are mapped back onto the
        # Principal columns ``name`` / ``display_name`` for the
        # storage write — see :class:`UserBase`. Password +
        # require-change flag live on the ``user_passwords`` row,
        # handled separately.
        update_data = user_in.model_dump(exclude_unset=True)
        if "username" in update_data:
            update_data["name"] = update_data.pop("username")
        if "full_name" in update_data:
            update_data["display_name"] = update_data.pop("full_name")
        update_data.pop("password", None)
        require_change = update_data.pop("require_password_change", False)
        # ``source`` is written through the switch-validated path
        # below rather than as-is from ``update_data``: sending
        # ``{"source": null}`` explicitly would otherwise write NULL
        # to a NOT NULL column, and using the client's raw value
        # bypasses the enum check that lives at the schema layer.
        update_data.pop("source", None)
        if is_switching:
            update_data["source"] = new_source
        # The class was checked above; the policy is stored by its value,
        # not the enum object the dump carries.
        if sets_class:
            update_data["request_priority_class_id"] = checked_class
        if "request_priority_policy" in update_data:
            update_data["request_priority_policy"] = RequestPriorityPolicyEnum(
                update_data["request_priority_policy"]
            ).value

        # Single transaction across all three writes (source column,
        # password row create, password row clear). Otherwise a
        # ``clear_password`` failure on a Local → SSO switch would
        # leave the row committed with ``source=SSO`` while the local
        # password hash is still verifiable — exactly the /login
        # bypass state the switch is meant to eliminate. Matches
        # :func:`create_user`'s ``auto_commit=False`` composition.
        service = UserService(session)
        old_name = user.name
        await service.update(user, update_data, auto_commit=False)
        if user_in.password:
            await set_password(
                session,
                user.id,
                user_in.password,
                require_password_change=require_change,
                auto_commit=False,
            )
        if is_switching and new_source != AuthProviderEnum.Local:
            # Local → SSO: drop the local password so /login can't be
            # used as a parallel ingress that bypasses the IdP.
            await clear_password(session, user.id, auto_commit=False)
        await session.commit()
        # Cache invalidation runs *after* the commit so a concurrent
        # read during the transaction's window can't refill the entry
        # from the pre-commit row and outlive our invalidation.
        await service.invalidate_cache(user, old_name=old_name)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update user: {e}")

    return await _to_user_public(session, user)


@router.patch("/{id}/activation", response_model=UserPublic)
async def update_user_activation(
    session: SessionDep, id: int, activation_data: UserActivationUpdate
):
    """
    Activate or deactivate a user account.
    Only administrators can perform this action.
    """
    user = await User.one_by_id(session, id)
    if not user:
        raise NotFoundException(message="User not found")

    changed = user.is_active != activation_data.is_active
    if not changed:
        return await _to_user_public(session, user)

    if (
        user.is_active
        and activation_data.is_active is False
        and await is_only_admin_user(session, user)
    ):
        raise ConflictException(message="Cannot deactivate the only admin user")

    try:
        await UserService(session).update(
            user, {"is_active": activation_data.is_active}
        )
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update user activation: {e}"
        )

    return await _to_user_public(session, user)


@router.delete("/{id}")
async def delete_user(session: SessionDep, id: int):
    user_service = UserService(session)
    user = await user_service.get_by_id(id)
    if not user:
        raise NotFoundException(message="User not found")

    if await is_only_admin_user(session, user):
        raise ConflictException(message="Cannot delete the only admin user")

    # After identity consolidation the user IS its own principal, so
    # deleting the user row also tears down every resource owned by
    # ``owner_principal_id == user.id`` via FK CASCADE. No separate
    # principal row to clean up.
    try:
        await user_service.delete(user)
    except HTTPException:
        raise
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to delete user: {e}")


async def is_only_admin_user(session: SessionDep, user: User) -> bool:
    if not user.is_admin:
        return False
    admin_count = await User.count_by_fields(
        session, {"is_admin": True, "is_active": True}
    )
    return admin_count == 1


me_router = APIRouter()


@me_router.get("/me", response_model=UserPublic)
async def get_user_me(session: SessionDep, user: CurrentUserDep):
    return await _to_user_public(session, user)


@me_router.put("/me", response_model=UserPublic)
async def update_user_me(
    session: SessionDep, user: CurrentUserDep, user_in: UserSelfUpdate
):
    # See the guard in :func:`create_user` — same /login bypass.
    if user.source != AuthProviderEnum.Local and user_in.password:
        raise InvalidException(
            message=f"Password must not be set for {user.source} users."
        )

    try:
        update_data = user_in.model_dump(exclude_none=True)
        if "full_name" in update_data:
            update_data["display_name"] = update_data.pop("full_name")
        plain = update_data.pop("password", None)
        await UserService(session).update(user, update_data)
        if plain:
            await set_password(session, user.id, plain)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update user: {e}")

    return await _to_user_public(session, user)


# User-search endpoint accessible to org owners (any) and platform
# admins, so the Add Member picker works without the admin-gated full
# /users endpoint. Returns the standard UsersPublic page.
directory_router = APIRouter()


@directory_router.get("/user-directory", response_model=UsersPublic)
async def list_user_directory(
    ctx: TenantContextDep,
    page: int = 1,
    perPage: int = 30,
    search: str = None,
    # ``scope=current_org`` narrows results to USER principals that are
    # members of the request's current Org (directly or via a Group
    # joined to that Org). Used by pickers whose surrounding list is
    # already Org-scoped (e.g. the API keys "Filter by creator" select)
    # so the picker options match the rows the user can actually see.
    # Silently ignored when the request has no Org context — platform
    # admins in "All orgs" mode keep getting the full directory.
    scope: str = None,
):
    if not ctx.is_platform_admin and ctx.org_role != OrgRole.OWNER:
        raise ForbiddenException(message="Insufficient permission")
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search, "display_name": search}
    extra_conditions = []
    if scope == "current_org" and ctx.has_org_context:
        extra_conditions.append(
            User.id.in_(_org_member_user_ids_subquery(ctx.current_principal_id))
        )
    async with async_session() as session:
        result = await User.paginated_by_query(
            session=session,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions or None,
            page=page,
            per_page=perPage,
            fields={
                "kind": PrincipalType.USER,
                "deleted_at": None,
            },
        )
        return await _to_users_public(session, result)


def _org_member_user_ids_subquery(org_principal_id: int):
    """USER principal ids reachable as members of an Org.

    Mirrors the two membership paths in
    :func:`gpustack.api.tenant._resolve_effective_org_role`: a direct
    ``(parent=org, member=user)`` row, or via a Group that is itself
    a member of the Org. Soft-deleted rows on either hop are excluded.
    """
    direct = (
        select(PrincipalMembership.member_principal_id)
        .join(
            Principal,
            Principal.id == PrincipalMembership.member_principal_id,
        )
        .where(
            PrincipalMembership.parent_principal_id == org_principal_id,
            PrincipalMembership.deleted_at.is_(None),
            Principal.kind == PrincipalType.USER,
            Principal.deleted_at.is_(None),
        )
    )
    org_pm = aliased(PrincipalMembership)
    group_pm = aliased(PrincipalMembership)
    via_group = (
        select(group_pm.member_principal_id)
        .join(org_pm, org_pm.member_principal_id == group_pm.parent_principal_id)
        .join(Principal, Principal.id == group_pm.parent_principal_id)
        .where(
            org_pm.parent_principal_id == org_principal_id,
            org_pm.deleted_at.is_(None),
            group_pm.deleted_at.is_(None),
            Principal.kind == PrincipalType.GROUP,
            Principal.deleted_at.is_(None),
        )
    )
    return direct.union_all(via_group)
