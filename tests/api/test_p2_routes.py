"""Unit tests for P2 (Org / Group / Membership / cluster_access) route logic.

The codebase pattern for tests in this repo is mock-based; we follow that
here. Coverage focuses on the authorization branches and the corner cases
that aren't trivially expressible in declarative SQL constraints.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import mysql

from gpustack.api.exceptions import (
    AlreadyExistsException,
    ConflictException,
    ForbiddenException,
    InvalidException,
    NotFoundException,
)
from gpustack.routes import (
    cluster_access as cluster_access_route,
    dashboard as dashboard_route,
    organization_members,
    organizations as organizations_route,
    user_groups as user_groups_route,
)
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
)


def _ctx(
    *,
    user_id: int = 1,
    user_principal_id: int = 100,
    is_admin: bool = False,
    current_principal_id: int | None = None,
    org_role: OrgRole | None = None,
):
    ctx = MagicMock()
    ctx.user = MagicMock()
    ctx.user.id = user_id
    ctx.user.principal_id = user_principal_id
    ctx.is_platform_admin = is_admin
    ctx.current_principal_id = current_principal_id
    ctx.org_role = org_role
    return ctx


def _principal(
    id: int = 10,
    kind: PrincipalType = PrincipalType.ORG,
    display_name: str = "Acme",
    name: str | None = "acme",
):
    p = MagicMock(spec=Principal)
    p.id = id
    p.kind = kind
    p.name = name
    p.display_name = display_name
    p.description = None
    p.deleted_at = None
    p.created_at = datetime.now(timezone.utc).replace(tzinfo=None)
    p.updated_at = p.created_at
    return p


def _session_returning(*results):
    """Make a mock async session whose successive .exec() return the queued results."""
    session = MagicMock()
    queue = []
    for value in results:
        result = MagicMock()
        if isinstance(value, list):
            scalars = MagicMock()
            scalars.all = MagicMock(return_value=value)
            result.scalars = MagicMock(return_value=scalars)
            result.first = MagicMock(return_value=value[0] if value else None)
            result.all = MagicMock(return_value=value)
        else:
            result.scalar_one_or_none = MagicMock(return_value=value)
            result.first = MagicMock(return_value=value)
        queue.append(result)
    session.exec = AsyncMock(side_effect=queue)
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.refresh = AsyncMock()
    session.delete = AsyncMock()
    session.add = MagicMock()
    return session


# ---- _can_manage (organization_members) ------------------------------------


def test_can_manage_platform_admin_always():
    ctx = _ctx(is_admin=True)
    assert organization_members._can_manage(ctx, 1) is True
    assert organization_members._can_manage(ctx, 99) is True


def test_can_manage_admin_in_org_can_manage():
    ctx = _ctx(current_principal_id=10, org_role=OrgRole.OWNER)
    assert organization_members._can_manage(ctx, 10) is True


def test_can_manage_admin_cannot_manage_other_org():
    ctx = _ctx(current_principal_id=10, org_role=OrgRole.OWNER)
    assert organization_members._can_manage(ctx, 99) is False


def test_can_manage_member_cannot_manage():
    ctx = _ctx(current_principal_id=10, org_role=OrgRole.MEMBER)
    assert organization_members._can_manage(ctx, 10) is False


# ---- organizations route ---------------------------------------------------


@pytest.mark.asyncio
async def test_create_organization_rejects_duplicate_name():
    # Non-GROUP principal already holding the name → reject.
    session = _session_returning(_principal(display_name="Existing", name="acme"))
    with pytest.raises(AlreadyExistsException):
        await organizations_route.create_organization(
            session=session,
            org_in=organizations_route.OrganizationCreate(
                display_name="Acme", name="acme"
            ),
        )


@pytest.mark.asyncio
async def test_delete_platform_org_blocked(monkeypatch):
    platform = _principal(id=1, display_name="Platform", name="default")
    monkeypatch.setattr(
        organizations_route.Principal,
        "one_by_id",
        AsyncMock(return_value=platform),
    )
    with pytest.raises(ConflictException):
        await organizations_route.delete_organization(session=MagicMock(), id=1)


@pytest.mark.asyncio
async def test_delete_org_blocked_when_resources_exist(monkeypatch):
    org = _principal(id=2, display_name="Acme", name="acme")
    monkeypatch.setattr(
        organizations_route.Principal,
        "one_by_id",
        AsyncMock(return_value=org),
    )
    monkeypatch.setattr(
        organizations_route,
        "_has_resources",
        AsyncMock(return_value=["models", "api_keys"]),
    )
    with pytest.raises(ConflictException) as excinfo:
        await organizations_route.delete_organization(session=MagicMock(), id=2)
    assert "models" in excinfo.value.message


# ---- organization_members route -------------------------------------------


def _patch_org_and_member(monkeypatch, org, member_principal):
    """Both ``_load_org`` and ``_resolve_member_principal`` use
    ``Principal.one_by_id`` — order matches the route handler's calls.
    """
    monkeypatch.setattr(
        organization_members.Principal,
        "one_by_id",
        AsyncMock(side_effect=[org, member_principal]),
    )


@pytest.mark.asyncio
async def test_remove_only_owner_blocked(monkeypatch):
    org = _principal(id=10, display_name="Acme", name="acme")
    member = _principal(
        id=200, kind=PrincipalType.USER, display_name="user-2", name="user-2"
    )
    membership = MagicMock(spec=PrincipalMembership)
    membership.parent_principal_id = 10
    membership.member_principal_id = 200
    membership.role = OrgRole.OWNER
    membership.deleted_at = None
    _patch_org_and_member(monkeypatch, org, member)
    monkeypatch.setattr(
        organization_members,
        "_find_membership",
        AsyncMock(return_value=membership),
    )
    monkeypatch.setattr(
        organization_members,
        "_has_other_owner",
        AsyncMock(return_value=False),
    )
    ctx = _ctx(is_admin=True)
    with pytest.raises(ConflictException):
        await organization_members.remove_org_member(
            session=MagicMock(), ctx=ctx, org_id=10, principal_id=200
        )


@pytest.mark.asyncio
async def test_demote_only_owner_blocked(monkeypatch):
    org = _principal(id=10, display_name="Acme", name="acme")
    member = _principal(
        id=200, kind=PrincipalType.USER, display_name="user-2", name="user-2"
    )
    membership = MagicMock(spec=PrincipalMembership)
    membership.parent_principal_id = 10
    membership.member_principal_id = 200
    membership.role = OrgRole.OWNER
    membership.deleted_at = None
    _patch_org_and_member(monkeypatch, org, member)
    monkeypatch.setattr(
        organization_members,
        "_find_membership",
        AsyncMock(return_value=membership),
    )
    monkeypatch.setattr(
        organization_members,
        "_has_other_owner",
        AsyncMock(return_value=False),
    )
    ctx = _ctx(is_admin=True)
    with pytest.raises(ConflictException):
        await organization_members.update_org_member(
            session=MagicMock(),
            ctx=ctx,
            org_id=10,
            principal_id=200,
            body=organization_members.MembershipUpdate(role=OrgRole.MEMBER),
        )


@pytest.mark.asyncio
async def test_remove_only_owner_blocked_for_group_owner(monkeypatch):
    """Removing a GROUP-OWNER should be blocked just like a USER-OWNER
    when it's the last owner — the unified API treats both kinds
    symmetrically.
    """
    org = _principal(id=10, display_name="Acme", name="acme")
    group = _principal(
        id=300, kind=PrincipalType.GROUP, display_name=None, name="gpu-admins"
    )
    membership = MagicMock(spec=PrincipalMembership)
    membership.parent_principal_id = 10
    membership.member_principal_id = 300
    membership.role = OrgRole.OWNER
    membership.deleted_at = None
    _patch_org_and_member(monkeypatch, org, group)
    monkeypatch.setattr(
        organization_members,
        "_find_membership",
        AsyncMock(return_value=membership),
    )
    monkeypatch.setattr(
        organization_members,
        "_has_other_owner",
        AsyncMock(return_value=False),
    )
    ctx = _ctx(is_admin=True)
    with pytest.raises(ConflictException):
        await organization_members.remove_org_member(
            session=MagicMock(), ctx=ctx, org_id=10, principal_id=300
        )


@pytest.mark.asyncio
async def test_has_other_owner_recognises_user_owner():
    """A live USER-OWNER counts as another owner — the simple case."""
    session = _session_returning([1])  # the single-row "found" sentinel
    assert (
        await organization_members._has_other_owner(
            session, org_principal_id=10, exclude_member_principal_id=99
        )
        is True
    )


@pytest.mark.asyncio
async def test_has_other_owner_rejects_empty_group_owner():
    """A GROUP-OWNER whose group has no active user-members confers
    OWNER on nobody, so the guard must treat it as "no other owner".
    The query filters such groups out via the EXISTS subquery; an
    empty result set proves that filter fires.
    """
    session = _session_returning([])  # no rows survive the EXISTS filter
    assert (
        await organization_members._has_other_owner(
            session, org_principal_id=10, exclude_member_principal_id=99
        )
        is False
    )


@pytest.mark.asyncio
async def test_remove_user_member_invalidates_access_cache(monkeypatch):
    """Removing a USER from an Org must bust that user's
    ``get_user_accessible_model_names`` cache; otherwise an existing
    session keeps hitting the cached set (which still includes the Org's
    routes) until TTL expiry.
    """
    org = _principal(id=10, display_name="Acme", name="acme")
    member = _principal(
        id=200, kind=PrincipalType.USER, display_name="user-2", name="user-2"
    )
    membership = MagicMock(spec=PrincipalMembership)
    membership.parent_principal_id = 10
    membership.member_principal_id = 200
    membership.role = OrgRole.MEMBER
    membership.deleted_at = None
    membership.delete = AsyncMock()
    _patch_org_and_member(monkeypatch, org, member)
    monkeypatch.setattr(
        organization_members,
        "_find_membership",
        AsyncMock(return_value=membership),
    )
    invalidated = AsyncMock()
    monkeypatch.setattr(
        organization_members, "delete_accessible_model_cache", invalidated
    )
    # USER member: _affected_user_ids skips session.exec (no groups to
    # expand), so the only call is the API-key precheck — empty result
    # means no live keys block the removal.
    session = _session_returning([])
    ctx = _ctx(is_admin=True)
    await organization_members.remove_org_member(
        session=session, ctx=ctx, org_id=10, principal_id=200
    )
    membership.delete.assert_awaited_once()
    invalidated.assert_awaited_once_with(200)


@pytest.mark.asyncio
async def test_remove_user_member_blocked_when_api_keys_exist(monkeypatch):
    """API-key auth resolves the Org from ``owner_principal_id``, not
    the caller's membership, so a key keeps working after its creator
    is removed from the Org. The removal must be refused until those
    keys are deleted.
    """
    org = _principal(id=10, display_name="Acme", name="acme")
    member = _principal(
        id=200, kind=PrincipalType.USER, display_name="user-2", name="user-2"
    )
    membership = MagicMock(spec=PrincipalMembership)
    membership.parent_principal_id = 10
    membership.member_principal_id = 200
    membership.role = OrgRole.MEMBER
    membership.deleted_at = None
    membership.delete = AsyncMock()
    _patch_org_and_member(monkeypatch, org, member)
    monkeypatch.setattr(
        organization_members,
        "_find_membership",
        AsyncMock(return_value=membership),
    )
    invalidated = AsyncMock()
    monkeypatch.setattr(
        organization_members, "delete_accessible_model_cache", invalidated
    )
    # Single session.exec(): API-key precheck returns two live keys.
    session = _session_returning(["prod-key", "ci-key"])
    ctx = _ctx(is_admin=True)
    with pytest.raises(ConflictException) as excinfo:
        await organization_members.remove_org_member(
            session=session, ctx=ctx, org_id=10, principal_id=200
        )
    assert "prod-key" in excinfo.value.message
    assert "ci-key" in excinfo.value.message
    membership.delete.assert_not_awaited()
    invalidated.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_group_member_invalidates_each_user(monkeypatch):
    """Removing a GROUP from an Org fans cache invalidation out to every
    active user in the group — they lose Org-mediated access via the
    transitive branch of ``principal_users`` and any cached
    accessible-model set must be cleared per user.
    """
    org = _principal(id=10, display_name="Acme", name="acme")
    group = _principal(
        id=300, kind=PrincipalType.GROUP, display_name=None, name="gpu-admins"
    )
    membership = MagicMock(spec=PrincipalMembership)
    membership.parent_principal_id = 10
    membership.member_principal_id = 300
    membership.role = OrgRole.MEMBER
    membership.deleted_at = None
    membership.delete = AsyncMock()
    _patch_org_and_member(monkeypatch, org, group)
    monkeypatch.setattr(
        organization_members,
        "_find_membership",
        AsyncMock(return_value=membership),
    )
    # First session.exec(): _affected_user_ids expands the group into
    # its active user-principal ids. Second: the API-key precheck —
    # empty result means no live keys block the removal.
    session = _session_returning([501, 502], [])
    invalidated = AsyncMock()
    monkeypatch.setattr(
        organization_members, "delete_accessible_model_cache", invalidated
    )
    ctx = _ctx(is_admin=True)
    await organization_members.remove_org_member(
        session=session, ctx=ctx, org_id=10, principal_id=300
    )
    invalidated.assert_awaited_once()
    assert set(invalidated.await_args.args) == {501, 502}


# ---- cluster_access route --------------------------------------------------


@pytest.mark.asyncio
async def test_grant_cluster_access_validates_principal(monkeypatch):
    cluster = MagicMock()
    cluster.id = 1
    cluster.deleted_at = None
    monkeypatch.setattr(
        cluster_access_route.Cluster,
        "one_by_id",
        AsyncMock(return_value=cluster),
    )
    monkeypatch.setattr(
        cluster_access_route.Principal,
        "one_by_id",
        AsyncMock(return_value=None),  # principal does not exist
    )
    ctx = _ctx(is_admin=True)
    with pytest.raises(InvalidException):
        await cluster_access_route.grant_cluster_access(
            session=MagicMock(),
            ctx=ctx,
            cluster_id=1,
            body=cluster_access_route.ClusterAccessGrant(
                principal_type=PrincipalType.ORG, principal_id=999
            ),
        )


@pytest.mark.asyncio
async def test_grant_cluster_access_rejects_duplicate(monkeypatch):
    cluster = MagicMock()
    cluster.id = 1
    cluster.deleted_at = None
    org = _principal(id=2, kind=PrincipalType.ORG, display_name="Acme", name="acme")
    monkeypatch.setattr(
        cluster_access_route.Cluster,
        "one_by_id",
        AsyncMock(return_value=cluster),
    )
    monkeypatch.setattr(
        cluster_access_route.Principal,
        "one_by_id",
        AsyncMock(return_value=org),
    )
    session = _session_returning([MagicMock()])  # exec returns existing row
    ctx = _ctx(is_admin=True)
    with pytest.raises(AlreadyExistsException):
        await cluster_access_route.grant_cluster_access(
            session=session,
            ctx=ctx,
            cluster_id=1,
            body=cluster_access_route.ClusterAccessGrant(
                principal_type=PrincipalType.ORG, principal_id=2
            ),
        )


@pytest.mark.asyncio
async def test_revoke_cluster_access_404_when_missing(monkeypatch):
    cluster = MagicMock()
    cluster.id = 1
    cluster.deleted_at = None
    monkeypatch.setattr(
        cluster_access_route.Cluster,
        "one_by_id",
        AsyncMock(return_value=cluster),
    )
    session = _session_returning(None)
    ctx = _ctx(is_admin=True)
    with pytest.raises(NotFoundException):
        await cluster_access_route.revoke_cluster_access(
            session=session,
            ctx=ctx,
            cluster_id=1,
            principal_id=42,
        )


# ---- user_groups route -----------------------------------------------------


@pytest.mark.asyncio
async def test_create_group_rejects_duplicate_name(monkeypatch):
    existing = _principal(
        id=5,
        kind=PrincipalType.GROUP,
        display_name=None,
        name="team-a",
    )
    monkeypatch.setattr(
        user_groups_route.Principal,
        "one_by_fields",
        AsyncMock(return_value=existing),
    )
    with pytest.raises(AlreadyExistsException):
        await user_groups_route.create_group(
            session=MagicMock(),
            body=user_groups_route.UserGroupCreate(name="team-a"),
        )


@pytest.mark.asyncio
async def test_add_group_members_rejects_missing_user(monkeypatch):
    group = _principal(
        id=5,
        kind=PrincipalType.GROUP,
        display_name=None,
        name="team-a",
    )
    monkeypatch.setattr(
        user_groups_route.Principal,
        "one_by_id",
        AsyncMock(return_value=group),
    )
    # Bulk user resolve returns []  → user 99 missing → NotFoundException.
    session = _session_returning([])
    with pytest.raises(NotFoundException):
        await user_groups_route.add_group_members(
            session=session,
            group_id=5,
            body=user_groups_route.GroupMembershipCreate(user_ids=[99]),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["postgresql", "mysql"])
@pytest.mark.parametrize("active_first", [None, True, False])
async def test_add_group_members_checks_membership_after_locking_group(
    monkeypatch, dialect, active_first
):
    group = _principal(id=5, kind=PrincipalType.GROUP, name="team-a")
    user = _principal(id=99, kind=PrincipalType.USER, name="user-99")
    load_group = AsyncMock(return_value=group)
    monkeypatch.setattr(user_groups_route.Principal, "one_by_id", load_group)
    archived = PrincipalMembership(
        id=1,
        parent_principal_id=group.id,
        member_principal_id=user.id,
        created_at=user.created_at,
        deleted_at=user.updated_at,
    )
    rows = [archived]
    if active_first is not None:
        current = PrincipalMembership(
            id=2, parent_principal_id=group.id, member_principal_id=user.id
        )
        rows.insert(0 if active_first else 1, current)
    session = _session_returning([user], rows)
    session.get_bind.return_value.dialect.name = dialect
    session.execute = AsyncMock()
    body = user_groups_route.GroupMembershipCreate(user_ids=[user.id])

    async def load_group_after_isolation_is_set(*args, **kwargs):
        if dialect == "postgresql":
            session.execute.assert_awaited_once()
            statement = session.execute.await_args.args[0]
            assert str(statement) == ("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        else:
            session.execute.assert_not_awaited()
        return group

    load_group.side_effect = load_group_after_isolation_is_set

    if active_first is not None:
        with pytest.raises(AlreadyExistsException):
            await user_groups_route.add_group_members(session, group.id, body)
        session.add.assert_not_called()
        session.commit.assert_not_awaited()
    else:
        result = await user_groups_route.add_group_members(session, group.id, body)
        assert [member.user_id for member in result] == [user.id]
        assert archived.deleted_at is None
        session.add.assert_called_once_with(archived)
        session.commit.assert_awaited_once()

    load_group.assert_awaited_once_with(
        session, group.id, for_update=True, refresh=True
    )
    membership_query = session.exec.await_args_list[-1].args[0]
    assert "FOR UPDATE" not in str(membership_query.compile(dialect=mysql.dialect()))


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["postgresql", "mysql"])
async def test_remove_group_member_locks_group_before_soft_deleting_membership(
    monkeypatch, dialect
):
    group = _principal(id=5, kind=PrincipalType.GROUP, name="team-a")
    user = _principal(id=99, kind=PrincipalType.USER, name="user-99")
    load_group = AsyncMock(return_value=group)
    monkeypatch.setattr(user_groups_route.Principal, "one_by_id", load_group)
    monkeypatch.setattr(
        user_groups_route, "_resolve_user", AsyncMock(return_value=user)
    )
    membership = MagicMock(spec=PrincipalMembership, delete=AsyncMock())
    session = _session_returning(membership)
    session.get_bind.return_value.dialect.name = dialect
    session.execute = AsyncMock()

    async def load_group_after_isolation_is_set(*args, **kwargs):
        if dialect == "postgresql":
            session.execute.assert_awaited_once()
            statement = session.execute.await_args.args[0]
            assert str(statement) == ("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        else:
            session.execute.assert_not_awaited()
        return group

    load_group.side_effect = load_group_after_isolation_is_set

    await user_groups_route.remove_group_member(session, group.id, user.id)

    load_group.assert_awaited_once_with(
        session, group.id, for_update=True, refresh=True
    )
    membership_query = session.exec.await_args.args[0]
    assert "FOR UPDATE" not in str(membership_query.compile(dialect=mysql.dialect()))
    membership.delete.assert_awaited_once_with(session, soft=True)


@pytest.mark.asyncio
async def test_add_group_members_invalidates_access_cache_after_commit(monkeypatch):
    """A group passes on every route shared with it, so each added user's
    ``get_user_accessible_model_names`` cache must be dropped. That happens
    only once the memberships are committed: an earlier flush could be
    refilled from the rows as they were before the change.
    """
    group = _principal(id=5, kind=PrincipalType.GROUP, name="team-a")
    users = [
        _principal(id=98, kind=PrincipalType.USER, name="user-98"),
        _principal(id=99, kind=PrincipalType.USER, name="user-99"),
    ]
    monkeypatch.setattr(
        user_groups_route.Principal, "one_by_id", AsyncMock(return_value=group)
    )
    # Bulk user resolve, then the existing-membership lookup (none yet).
    session = _session_returning(users, [])

    async def after_commit(*user_ids):
        session.commit.assert_awaited_once()

    invalidated = AsyncMock(side_effect=after_commit)
    monkeypatch.setattr(user_groups_route, "delete_accessible_model_cache", invalidated)

    await user_groups_route.add_group_members(
        session,
        group.id,
        user_groups_route.GroupMembershipCreate(user_ids=[98, 99, 98]),
    )

    invalidated.assert_awaited_once_with(98, 99)


@pytest.mark.asyncio
async def test_remove_group_member_invalidates_access_cache_after_delete(monkeypatch):
    """Leaving a group revokes the routes shared with it. Token auth
    authorizes from the cached accessible-model set, so the removed user's
    entry must be dropped once the membership is deleted; otherwise those
    routes stay usable until TTL expiry.
    """
    group = _principal(id=5, kind=PrincipalType.GROUP, name="team-a")
    user = _principal(id=99, kind=PrincipalType.USER, name="user-99")
    monkeypatch.setattr(
        user_groups_route.Principal, "one_by_id", AsyncMock(return_value=group)
    )
    monkeypatch.setattr(
        user_groups_route, "_resolve_user", AsyncMock(return_value=user)
    )
    membership = MagicMock(spec=PrincipalMembership, delete=AsyncMock())
    session = _session_returning(membership)

    async def after_delete(*user_ids):
        membership.delete.assert_awaited_once_with(session, soft=True)

    invalidated = AsyncMock(side_effect=after_delete)
    monkeypatch.setattr(user_groups_route, "delete_accessible_model_cache", invalidated)

    await user_groups_route.remove_group_member(session, group.id, user.id)

    invalidated.assert_awaited_once_with(99)


@pytest.mark.asyncio
async def test_delete_group_invalidates_access_cache_of_its_members(monkeypatch):
    """Deleting a group revokes the routes shared with it for every member.
    The members are only known while the group exists, so they are read
    before the delete and their cache entries are dropped after it.
    """
    group = _principal(id=5, kind=PrincipalType.GROUP, name="team-a")
    monkeypatch.setattr(
        user_groups_route.Principal, "one_by_id", AsyncMock(return_value=group)
    )
    # The only query is the member lookup.
    session = _session_returning([98, 99])

    async def delete_after_reading_members(*args, **kwargs):
        session.exec.assert_awaited_once()

    group.delete = AsyncMock(side_effect=delete_after_reading_members)

    async def after_delete(*user_ids):
        group.delete.assert_awaited_once_with(session)

    invalidated = AsyncMock(side_effect=after_delete)
    monkeypatch.setattr(user_groups_route, "delete_accessible_model_cache", invalidated)

    await user_groups_route.delete_group(session, group.id)

    invalidated.assert_awaited_once_with(98, 99)


# ---- _resolve_dashboard_scope ----------------------------------------------


def test_dashboard_scope_admin_all_mode_is_unscoped():
    # Platform admin without a pinned Org: aggregate everything, same as
    # before the multi-tenant refactor.
    ctx = _ctx(is_admin=True, current_principal_id=None)
    assert dashboard_route._resolve_dashboard_scope(ctx) is None


def test_dashboard_scope_admin_acting_as_org():
    # Platform admin acting inside an Org context: scope to that org.
    ctx = _ctx(is_admin=True, current_principal_id=10)
    assert dashboard_route._resolve_dashboard_scope(ctx) == 10


def test_dashboard_scope_org_owner_sees_their_org():
    ctx = _ctx(current_principal_id=10, org_role=OrgRole.OWNER)
    assert dashboard_route._resolve_dashboard_scope(ctx) == 10


def test_dashboard_scope_org_member_blocked():
    ctx = _ctx(current_principal_id=10, org_role=OrgRole.MEMBER)
    with pytest.raises(ForbiddenException):
        dashboard_route._resolve_dashboard_scope(ctx)


def test_dashboard_scope_non_admin_without_org_blocked():
    # Logged-in but no Org context and no admin flag — e.g. Personal
    # scope (org_role is never OWNER for the user's own USER-principal).
    ctx = _ctx(current_principal_id=None, org_role=None)
    with pytest.raises(ForbiddenException):
        dashboard_route._resolve_dashboard_scope(ctx)
