"""UserGroup management — platform admin only.

Groups are GROUP-kind ``Principal`` rows. They are peer-level
principals: no structural parent, no Org affiliation baked into the
row. A Group may be a member of zero or more Orgs via rows in
``principal_memberships`` with ``parent=Org, member=Group`` — managed
through the ``organization_members`` routes, not here.

User membership in a Group lives in ``principal_memberships`` too
(``parent=Group, member=User``, ``role=NULL``).
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import func, text
from sqlmodel import select

from gpustack.api.exceptions import (
    AlreadyExistsException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import require_org_role, require_platform_admin
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    RESERVED_PRINCIPAL_NAME_PREFIX,
    is_reserved_principal_name,
)
from gpustack.schemas.user_groups import (
    UserGroupCreate,
    UserGroupListParams,
    UserGroupMembershipPublic,
    UserGroupPublic,
    UserGroupUpdate,
    UserGroupsPublic,
)
from gpustack.schemas.users import User
from gpustack.server.deps import SessionDep
from gpustack.server.services import delete_accessible_model_cache

router = APIRouter()

_require_group_reader = [Depends(require_org_role(OrgRole.OWNER))]


class GroupMembershipCreate(BaseModel):
    user_ids: List[int]


async def _load_group(session, group_id: int, *, for_update: bool = False) -> Principal:
    """Load a user-curated group by id.

    Built-in reserved groups (``system/`` prefix) are deliberately
    hidden from the Group-CRUD surface — admins shouldn't be able to
    rename / delete them, and the Groups list page has no useful
    rendering for them (Members is always 0 since membership is
    implicit). They're still consumed by cluster_access / ACL views,
    which render principal_kind=GROUP grants directly.
    """
    group = await Principal.one_by_id(
        session, group_id, for_update=for_update, refresh=for_update
    )
    if (
        not group
        or group.deleted_at is not None
        or group.kind != PrincipalType.GROUP
        or is_reserved_principal_name(group.name)
    ):
        raise NotFoundException(message="Group not found")
    return group


async def _lock_group_for_membership_update(session, group_id: int) -> Principal:
    """Acquire the group lock before the route's first ordinary read."""
    if session.get_bind().dialect.name == "postgresql":
        # This must be the transaction's first statement so the membership
        # lookup gets a fresh READ COMMITTED snapshot after the parent lock.
        await session.execute(text("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"))
    return await _load_group(session, group_id, for_update=True)


async def _bulk_member_counts(session, group_ids: List[int]) -> Dict[int, int]:
    """Active user-count per group, in one COUNT GROUP BY query.

    Single query regardless of page size — avoids an N+1 over
    ``/groups/{id}/members`` from the UI. Groups absent from the
    result map have zero active members; callers default to 0.
    """
    if not group_ids:
        return {}
    stmt = (
        select(
            PrincipalMembership.parent_principal_id,
            func.count(PrincipalMembership.id),
        )
        .where(
            PrincipalMembership.parent_principal_id.in_(group_ids),
            PrincipalMembership.deleted_at.is_(None),
        )
        .group_by(PrincipalMembership.parent_principal_id)
    )
    return {row[0]: row[1] for row in (await session.exec(stmt)).all()}


async def _group_user_ids(session, group_id: int) -> List[int]:
    """Ids of the users that are active members of the group.

    A group passes on every route shared with it, directly or through an
    Org it belongs to, so these are the users whose cached
    ``get_user_accessible_model_names`` set depends on the group.
    """
    stmt = select(PrincipalMembership.member_principal_id).where(
        PrincipalMembership.parent_principal_id == group_id,
        PrincipalMembership.deleted_at.is_(None),
    )
    return list((await session.exec(stmt)).all())


def _index_group_memberships(
    memberships: List[PrincipalMembership],
) -> dict[int, PrincipalMembership]:
    """Prefer active rows when a member has both active and archived links."""
    existing_by_principal: dict[int, PrincipalMembership] = {}
    for membership in memberships:
        member_id = membership.member_principal_id
        current = existing_by_principal.get(member_id)
        if current is None or (
            current.deleted_at is not None and membership.deleted_at is None
        ):
            existing_by_principal[member_id] = membership
    return existing_by_principal


# ---- groups (platform-admin CRUD) ------------------------------------------


@router.get(
    "/groups",
    response_model=UserGroupsPublic,
    dependencies=_require_group_reader,
)
async def list_groups(
    session: SessionDep,
    params: UserGroupListParams = Depends(),
    search: Optional[str] = None,
    include_reserved: bool = False,
):
    """List all groups.

    Accessible to platform admins and Org owners (for member and ACL
    pickers). Group names are global identifiers in the system.

    By default reserved built-in groups (``system/…``) are excluded:
    the Groups CRUD page would render them as 0-member editable rows
    that the server then rejects on write. ACL pickers (cluster_access
    grant, model-route ACL, …) pass ``include_reserved=true`` so
    ``system/authenticated`` shows up and can be granted to.
    """
    fuzzy_fields = {"name": search} if search else {}
    extra_conditions = []
    if not include_reserved:
        extra_conditions.append(
            Principal.name.not_like(f"{RESERVED_PRINCIPAL_NAME_PREFIX}%"),
        )
    page = await Principal.paginated_by_query(
        session=session,
        fields={
            "kind": PrincipalType.GROUP,
            "deleted_at": None,
        },
        fuzzy_fields=fuzzy_fields,
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by,
        extra_conditions=extra_conditions,
    )
    counts = await _bulk_member_counts(session, [g.id for g in page.items])
    page.items = [
        UserGroupPublic.from_principal(g, member_count=counts.get(g.id, 0))
        for g in page.items
    ]
    return page


@router.get(
    "/groups/{group_id}",
    response_model=UserGroupPublic,
    dependencies=_require_group_reader,
)
async def get_group(session: SessionDep, group_id: int):
    group = await _load_group(session, group_id)
    counts = await _bulk_member_counts(session, [group.id])
    return UserGroupPublic.from_principal(group, member_count=counts.get(group.id, 0))


@router.post(
    "/groups",
    response_model=UserGroupPublic,
    dependencies=[Depends(require_platform_admin)],
)
async def create_group(session: SessionDep, body: UserGroupCreate):
    if is_reserved_principal_name(body.name):
        # ``system/`` is reserved for built-in principals
        # (``system/authenticated``, ``system/cluster-…``, …) that the
        # server seeds itself.
        raise InvalidException(
            message=(
                f"Group name must not start with "
                f"'{RESERVED_PRINCIPAL_NAME_PREFIX}' (reserved prefix)"
            )
        )
    existing = await Principal.one_by_fields(
        session,
        {
            "kind": PrincipalType.GROUP,
            "name": body.name,
            "deleted_at": None,
        },
    )
    if existing:
        raise AlreadyExistsException(
            message=f"Group with name '{body.name}' already exists."
        )

    try:
        group = Principal(
            kind=PrincipalType.GROUP,
            name=body.name,
            description=body.description,
            source=body.source,
        )
        created = await Principal.create(session, group)
    except Exception as e:
        raise InvalidException(message=f"Failed to create group: {e}")
    # New group has no members yet; skip the COUNT round trip.
    return UserGroupPublic.from_principal(created, member_count=0)


@router.put(
    "/groups/{group_id}",
    response_model=UserGroupPublic,
    dependencies=[Depends(require_platform_admin)],
)
async def update_group(session: SessionDep, group_id: int, body: UserGroupUpdate):
    group = await _load_group(session, group_id)

    if body.name != group.name:
        if is_reserved_principal_name(body.name):
            raise InvalidException(
                message=(
                    f"Group name must not start with "
                    f"'{RESERVED_PRINCIPAL_NAME_PREFIX}' (reserved prefix)"
                )
            )
        clash = await Principal.one_by_fields(
            session,
            {
                "kind": PrincipalType.GROUP,
                "name": body.name,
                "deleted_at": None,
            },
        )
        if clash and clash.id != group.id:
            raise AlreadyExistsException(
                message=f"Group with name '{body.name}' already exists."
            )

    try:
        await group.update(session, body.model_dump(exclude_unset=True))
    except Exception as e:
        raise InvalidException(message=f"Failed to update group: {e}")
    counts = await _bulk_member_counts(session, [group.id])
    return UserGroupPublic.from_principal(group, member_count=counts.get(group.id, 0))


@router.delete(
    "/groups/{group_id}",
    dependencies=[Depends(require_platform_admin)],
)
async def delete_group(session: SessionDep, group_id: int):
    group = await _load_group(session, group_id)
    # Read the members while the group still exists: once it is deleted
    # nothing names the users it covered.
    member_ids = await _group_user_ids(session, group.id)
    try:
        await group.delete(session)
    except Exception as e:
        raise InvalidException(message=f"Failed to delete group: {e}")

    # Deleting the group revokes every route shared with it. Token auth
    # authorizes from the cached accessible-model set, so drop it for each
    # former member instead of leaving the routes usable until TTL expiry.
    await delete_accessible_model_cache(*member_ids)


# ---- group members ---------------------------------------------------------


async def _resolve_user(session, user_id: int) -> Optional[User]:
    user = await User.one_by_id(session, user_id)
    if not user or user.kind != PrincipalType.USER or user.deleted_at is not None:
        return None
    return user


@router.get(
    "/groups/{group_id}/members",
    response_model=List[UserGroupMembershipPublic],
    dependencies=[Depends(require_platform_admin)],
)
async def list_group_members(session: SessionDep, group_id: int):
    await _load_group(session, group_id)

    stmt = select(PrincipalMembership).where(
        PrincipalMembership.parent_principal_id == group_id,
        PrincipalMembership.deleted_at.is_(None),
    )
    rows = list((await session.exec(stmt)).all())
    member_ids = {r.member_principal_id for r in rows}
    user_by_principal: dict[int, User] = {}
    if member_ids:
        result = await session.exec(select(User).where(User.id.in_(member_ids)))
        user_by_principal = {u.id: u for u in result.all()}
    out: List[UserGroupMembershipPublic] = []
    for r in rows:
        u = user_by_principal.get(r.member_principal_id)
        out.append(
            UserGroupMembershipPublic(
                user_id=getattr(u, "id", 0),
                group_id=group_id,
                created_at=r.created_at,
                username=getattr(u, "name", None),
                full_name=getattr(u, "display_name", None),
            )
        )
    return out


@router.post(
    "/groups/{group_id}/members",
    response_model=List[UserGroupMembershipPublic],
    dependencies=[Depends(require_platform_admin)],
)
async def add_group_members(
    session: SessionDep,
    group_id: int,
    body: GroupMembershipCreate,
):
    """Add one or more users to a group in a single request.

    All-or-nothing: validate every user up front; if any check fails,
    raise and write nothing. Otherwise all rows insert in a single
    transaction.
    """
    # Serialize writers even when there is no membership row to lock yet.
    await _lock_group_for_membership_update(session, group_id)

    if not body.user_ids:
        raise InvalidException(message="user_ids must not be empty")

    user_ids = list(dict.fromkeys(body.user_ids))

    rows = (await session.exec(select(User).where(User.id.in_(user_ids)))).all()
    users_by_id: dict[int, User] = {
        u.id: u for u in rows if u.kind == PrincipalType.USER and u.deleted_at is None
    }
    missing = [uid for uid in user_ids if uid not in users_by_id]
    if missing:
        raise NotFoundException(message=f"User(s) not found: {missing}")

    # After identity consolidation, a user's principal id IS user.id.
    principal_ids = list(users_by_id.keys())

    # Include soft-deleted rows so re-adding a user can revive the membership.
    # Keep this read non-locking to avoid MySQL gap locks across groups.
    existing_rows = (
        await session.exec(
            select(PrincipalMembership).where(
                PrincipalMembership.parent_principal_id == group_id,
                PrincipalMembership.member_principal_id.in_(principal_ids),
            )
        )
    ).all()
    existing_by_principal = _index_group_memberships(existing_rows)
    duplicates = [
        uid
        for uid in user_ids
        if (m := existing_by_principal.get(uid)) is not None and m.deleted_at is None
    ]
    if duplicates:
        raise AlreadyExistsException(
            message=f"User(s) already in group {group_id}: {duplicates}"
        )

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    stored_pairs: List[tuple[User, PrincipalMembership]] = []
    try:
        for uid in user_ids:
            user = users_by_id[uid]
            existing = existing_by_principal.get(user.id)
            if existing is not None:
                existing.deleted_at = None
                existing.updated_at = now
                session.add(existing)
                stored_pairs.append((user, existing))
            else:
                link = PrincipalMembership(
                    parent_principal_id=group_id,
                    member_principal_id=user.id,
                    role=None,
                    created_at=now,
                    updated_at=now,
                )
                session.add(link)
                stored_pairs.append((user, link))
        await session.commit()
    except Exception as e:
        await session.rollback()
        raise InvalidException(message=f"Failed to add group members: {e}")

    # Joining the group grants every route shared with it. Drop each added
    # user's cached accessible-model set so the grant applies to their next
    # request instead of after TTL expiry.
    await delete_accessible_model_cache(*user_ids)

    return [
        UserGroupMembershipPublic(
            user_id=user.id,
            group_id=group_id,
            created_at=link.created_at,
            username=user.name,
            full_name=user.display_name,
        )
        for user, link in stored_pairs
    ]


@router.delete(
    "/groups/{group_id}/members/{user_id}",
    dependencies=[Depends(require_platform_admin)],
)
async def remove_group_member(
    session: SessionDep,
    group_id: int,
    user_id: int,
):
    await _lock_group_for_membership_update(session, group_id)

    user = await _resolve_user(session, user_id)
    if not user:
        raise NotFoundException(message="Group membership not found")

    stmt = select(PrincipalMembership).where(
        PrincipalMembership.parent_principal_id == group_id,
        PrincipalMembership.member_principal_id == user.id,
        PrincipalMembership.deleted_at.is_(None),
    )
    link = (await session.exec(stmt)).first()
    if not link:
        raise NotFoundException(message="Group membership not found")

    try:
        await link.delete(session, soft=True)
    except Exception as e:
        await session.rollback()
        raise InvalidException(message=f"Failed to remove group member: {e}")

    # Leaving the group revokes every route shared with it. Token auth
    # authorizes from the cached accessible-model set, so drop it instead of
    # leaving those routes usable until TTL expiry.
    await delete_accessible_model_cache(user.id)
