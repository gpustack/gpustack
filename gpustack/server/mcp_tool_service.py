"""Governance for the MCP tool catalog: sync, access evaluation, tenant scoping.

A tool is governed separately from its provider but never escapes it. The
provider gate (the ``/my-mcp-servers`` consumption predicate) runs first; a tool
then adds its own ``enabled`` flag and an optional policy override. Inheriting
(``access_policy`` NULL) means "exactly the provider's access"; an override is
evaluated against the tool's own grants and can only narrow what the provider
already admits.

A delegated provider is the exception to the layering: its rows are seeded by
the platform, the edge renders no table for it, and the role policy on a row
(``owner`` / ``admin``) decides which callers see the tool at all.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlmodel import and_, col, or_, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.api.tenant import TenantContext, tenant_list_conditions
from gpustack.schemas.mcp_servers import (
    McpPrincipalAccess,
    McpServer,
    McpServerAuthzEnum,
    McpServerStateEnum,
    McpServerStatusEnum,
    McpTool,
    McpToolInfo,
    McpToolMember,
    McpToolPrincipalLink,
    McpToolPublic,
    McpToolAccessPolicyEnum,
    McpToolSyncResult,
    compute_mcp_tool_schema_hash,
    mcp_status_after_sync,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
)
from gpustack.server.bus import EventType
from gpustack.server.mcp_client import McpClientError, McpUpstreamAuth, discover_tools

logger = logging.getLogger(__name__)


def _upstream_auth(server: McpServer) -> McpUpstreamAuth:
    auth = server.auth or {}
    return McpUpstreamAuth(
        type=str(auth.get("type") or "none"),
        token=auth.get("token"),
        username=auth.get("username"),
        password=auth.get("password"),
        headers=auth.get("headers"),
    )


def _reconcile_tool_rows(
    session: AsyncSession,
    server: McpServer,
    upstream: Dict[str, Any],
    existing_by_name: Dict[str, McpTool],
    now: datetime,
    dry_run: bool,
) -> Tuple[List[McpToolInfo], List[str], List[str], List[str]]:
    """Merge one ``tools/list`` answer into the governed catalog.

    New tools land enabled, changed shapes refresh the snapshot while keeping
    governance (``enabled`` and the policy override are left alone), and
    vanished tools are marked disabled rather than deleted.
    """
    added: List[McpToolInfo] = []
    removed: List[str] = []
    schema_changed: List[str] = []
    unchanged: List[str] = []

    for name, tool in upstream.items():
        schema_hash = compute_mcp_tool_schema_hash(
            name, tool.description, tool.input_schema
        )
        if name not in existing_by_name:
            added.append(
                McpToolInfo(
                    name=name,
                    description=tool.description,
                    inputSchema=tool.input_schema,
                )
            )
            if not dry_run:
                # ``enabled`` takes the model default; the provider gate is
                # what limits who can call the new tool.
                session.add(
                    McpTool(
                        mcp_server_id=server.id,
                        name=name,
                        description=tool.description,
                        input_schema=tool.input_schema,
                        schema_hash=schema_hash,
                        last_seen_at=now,
                    )
                )
            continue
        row = existing_by_name[name]
        if row.schema_hash != schema_hash:
            schema_changed.append(name)
            if not dry_run:
                row.description = tool.description
                row.input_schema = tool.input_schema
                row.schema_hash = schema_hash
                row.last_seen_at = now
                session.add(row)
        else:
            unchanged.append(name)
            if not dry_run:
                row.last_seen_at = now
                session.add(row)

    for name, row in existing_by_name.items():
        if name not in upstream:
            removed.append(name)
            if not dry_run:
                row.enabled = False
                session.add(row)

    return added, removed, schema_changed, unchanged


def effective_tool_policy(tool: McpTool, server: McpServer) -> McpToolAccessPolicyEnum:
    """The policy actually evaluated for a tool: its override, else the provider's."""
    policy = (
        tool.access_policy if tool.access_policy is not None else server.access_policy
    )
    return McpToolAccessPolicyEnum(policy.value)


def tool_public(tool: McpTool, server: McpServer) -> McpToolPublic:
    data = tool.model_dump()
    data["server_slug"] = server.slug
    data["server_name"] = server.name
    data["effective_access_policy"] = effective_tool_policy(tool, server)
    return McpToolPublic.model_validate(data)


def tool_member(tool: McpTool, server: McpServer) -> McpToolMember:
    """Project a tool for a consumer: what it is, not how it is governed."""
    return McpToolMember(
        id=tool.id,
        mcp_server_id=tool.mcp_server_id,
        name=tool.name,
        display_name=tool.display_name,
        description=tool.description,
        input_schema=tool.input_schema,
        annotations=tool.annotations,
        enabled=tool.enabled,
        server_slug=server.slug,
        server_name=server.name,
        last_seen_at=tool.last_seen_at,
        created_at=tool.created_at,
    )


async def tool_allowed_for_user(
    session: AsyncSession, tool: McpTool, server: McpServer, user: Optional[Any]
) -> bool:
    """The data-plane check for one tool: provider gate AND tool-level filter.

    The provider gate is the ceiling — a tool can never admit someone the
    provider denies. An inherited tool rides the provider's decision entirely;
    an override is evaluated against the tool's own policy and grants.
    """
    from gpustack.routes.mcp_servers import (
        _user_principal_ids,
        mcp_server_allowed_for_user,
    )

    if not await mcp_server_allowed_for_user(session, server, user):
        return False
    if not tool.enabled:
        return False
    if tool.access_policy is None:
        # Inherit: the provider gate already decided access.
        return True
    policy = tool.access_policy
    # The role policies are evaluated by the hub's listing filter against the
    # caller's role, which this data-plane check does not see; a row carrying
    # one belongs to a delegated provider whose calls never reach this path.
    if policy == AccessPolicyEnum.PUBLIC:
        return True
    if user is None:
        return False
    if user.is_admin:
        return True
    if policy == AccessPolicyEnum.AUTHED:
        return True
    granted = set(
        (
            await session.exec(
                select(McpToolPrincipalLink.principal_id).where(
                    McpToolPrincipalLink.tool_id == tool.id,
                    McpToolPrincipalLink.deleted_at.is_(None),
                )
            )
        ).all()
    )
    if not granted:
        return False
    caller_ids = await _user_principal_ids(session, user.id)
    return bool(granted & caller_ids)


async def management_tool_conditions(
    session: AsyncSession, ctx: TenantContext
) -> List[Any]:
    """Scope the management catalog to tools whose provider the caller may see.

    Tools carry no owner of their own; visibility rides the parent server's
    Org. A platform admin in All mode sees every tool.
    """
    server_conditions = list(tenant_list_conditions(ctx, McpServer))
    server_conditions.append(McpServer.deleted_at.is_(None))
    visible_servers = select(McpServer.id).where(*server_conditions)
    return [
        McpTool.deleted_at.is_(None),
        col(McpTool.mcp_server_id).in_(visible_servers),
    ]


async def callable_tool_conditions(
    session: AsyncSession, ctx: TenantContext
) -> List[Any]:
    """SQL mirror of :func:`tool_allowed_for_user` for the consumption catalog.

    The provider gate is the consumption subquery; on top of it a tool must be
    enabled and either inherit, override to PUBLIC/AUTHED, or carry a live grant
    naming the caller when it overrides to ALLOWED_PRINCIPALS. A delegated
    provider's seeded rows are filtered by the role policy on the row instead:
    the same verdict the hub's listing filter reaches by tool name.
    """
    from gpustack.routes.mcp_servers import (
        _consumption_conditions,
        _consumption_principal_ids,
    )

    server_conditions = await _consumption_conditions(session, ctx)
    governed_servers = select(McpServer.id).where(
        *server_conditions, col(McpServer.authz) != McpServerAuthzEnum.DELEGATED
    )
    delegated_servers = select(McpServer.id).where(
        *server_conditions, col(McpServer.authz) == McpServerAuthzEnum.DELEGATED
    )
    governed: List[Any] = [
        McpTool.deleted_at.is_(None),
        col(McpTool.enabled).is_(True),
        col(McpTool.mcp_server_id).in_(governed_servers),
    ]
    if not (ctx.is_platform_admin and ctx.current_principal_id is None):
        caller_ids = await _consumption_principal_ids(session, ctx)
        if not caller_ids:
            governed.append(col(McpTool.access_policy).is_(None))
        else:
            tool_grant_exists = (
                select(McpToolPrincipalLink.id)
                .where(
                    McpToolPrincipalLink.tool_id == McpTool.id,
                    McpToolPrincipalLink.principal_id.in_(tuple(sorted(caller_ids))),
                    McpToolPrincipalLink.deleted_at.is_(None),
                )
                .exists()
            )
            governed.append(
                or_(
                    col(McpTool.access_policy).is_(None),
                    col(McpTool.access_policy).in_(
                        (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED)
                    ),
                    tool_grant_exists,
                )
            )
    # The role half of the assistant's own gate: a USER who is a platform
    # admin or the acting Org's OWNER may use the owner tools, a platform
    # admin the admin tools. (The scope half lives with the caller's request.)
    role_policies: List[Any] = [col(McpTool.access_policy).is_(None)]
    if ctx.user.kind == PrincipalType.USER and (
        ctx.is_platform_admin or ctx.org_role == OrgRole.OWNER
    ):
        role_policies.append(
            col(McpTool.access_policy) == McpToolAccessPolicyEnum.OWNER
        )
    if ctx.user.kind == PrincipalType.USER and ctx.is_platform_admin:
        role_policies.append(
            col(McpTool.access_policy) == McpToolAccessPolicyEnum.ADMIN
        )
    delegated: List[Any] = [
        McpTool.deleted_at.is_(None),
        col(McpTool.enabled).is_(True),
        col(McpTool.mcp_server_id).in_(delegated_servers),
        or_(*role_policies),
    ]
    return [or_(and_(*governed), and_(*delegated))]


async def sync_mcp_tools(
    session: AsyncSession, server: McpServer, dry_run: bool
) -> McpToolSyncResult:
    """Reconcile the catalog against a live ``tools/list``.

    A dry_run only reports the diff and writes nothing. An apply adds new tools
    enabled, refreshes the snapshot of changed tools while keeping their
    governance state, and marks vanished tools disabled rather than deleting
    them, so the row survives for audit.
    """
    if server.builtin:
        raise BadRequestException(
            message="The built-in MCP server's tools are seeded by the platform"
        )
    if server.state == McpServerStateEnum.DISABLED:
        return McpToolSyncResult(
            dry_run=dry_run,
            status=McpServerStatusEnum.DISABLED,
            applied=False,
        )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        result = await discover_tools(
            server.endpoint_url, server.transport.value, _upstream_auth(server)
        )
    except McpClientError as e:
        status, reason, message = mcp_status_after_sync(
            state=server.state,
            session_required=bool(getattr(server, "session_required", False)),
            success=False,
            message=str(e),
        )
        if not dry_run:
            # Through update(): the row change publishes the server UPDATED
            # event the controller and the watch streams act on, so a failed
            # sync reaches the gateway rule without waiting for a resync.
            await server.update(
                session,
                source={
                    "status": status,
                    "status_reason": reason,
                    "status_message": message,
                    "last_synced_at": now,
                },
                auto_commit=False,
            )
            await session.commit()
        return McpToolSyncResult(
            dry_run=dry_run,
            status=status,
            status_reason=reason,
            status_message=message,
            last_synced_at=now if not dry_run else None,
            session_required=bool(getattr(server, "session_required", False)),
            protocol_version=getattr(server, "protocol_version", None),
        )

    upstream = {tool.name: tool for tool in result.tools}
    existing = list(
        (
            await session.exec(
                select(McpTool).where(
                    McpTool.mcp_server_id == server.id,
                    McpTool.deleted_at.is_(None),
                )
            )
        ).all()
    )
    existing_by_name = {tool.name: tool for tool in existing}

    added, removed, schema_changed, unchanged = _reconcile_tool_rows(
        session, server, upstream, existing_by_name, now, dry_run
    )
    status, reason, message = mcp_status_after_sync(
        state=server.state,
        session_required=result.session_required,
        success=True,
    )

    if not dry_run:
        # Learned from the initialize response; an apply persists it with the
        # rest of the reconcile, a dry run only reports it in the result. The
        # write goes through update() so the UPDATED event follows the commit.
        await server.update(
            session,
            source={
                "session_required": result.session_required,
                "protocol_version": result.protocol_version,
                "last_synced_at": now,
                "status": status,
                "status_reason": reason,
                "status_message": message,
            },
            auto_commit=False,
        )
        await session.commit()

    return McpToolSyncResult(
        dry_run=dry_run,
        status=status,
        status_reason=reason,
        status_message=message,
        last_synced_at=now if not dry_run else None,
        added=added,
        removed=removed,
        schema_changed=schema_changed,
        unchanged=unchanged,
        session_required=result.session_required,
        protocol_version=result.protocol_version,
        applied=not dry_run,
    )


async def hub_listed_tools(session: AsyncSession, ctx: TenantContext) -> List[Any]:
    """The governed tools the aggregate hub advertises.

    Only a server whose spec state is ``enabled`` is aggregated: ``direct`` is
    served on its own path and ``disabled`` is served nowhere. Its tools must
    still pass the consumption rule and be enabled, so a tool can be callable
    on its provider's own path without being aggregated into the hub. Returns
    ``(tool, server)`` pairs so the hub can namespace each tool under its
    provider slug.
    """
    conditions = await callable_tool_conditions(session, ctx)
    tools = list((await session.exec(select(McpTool).where(*conditions))).all())
    server_ids = {tool.mcp_server_id for tool in tools}
    if not server_ids:
        return []
    servers = (
        await session.exec(
            select(McpServer).where(
                col(McpServer.id).in_(server_ids),
                col(McpServer.state).in_((McpServerStateEnum.ENABLED,)),
            )
        )
    ).all()
    by_id = {server.id: server for server in servers}
    return [
        (tool, by_id[tool.mcp_server_id])
        for tool in tools
        if tool.mcp_server_id in by_id
    ]


async def get_server_tool(
    session: AsyncSession, server_id: int, name: str
) -> Optional[McpTool]:
    """One governed tool by provider and upstream name, or None."""
    return (
        await session.exec(
            select(McpTool).where(
                McpTool.mcp_server_id == server_id,
                McpTool.name == name,
                McpTool.deleted_at.is_(None),
            )
        )
    ).first()


async def list_tool_principals(
    session: AsyncSession, tool_id: int
) -> List[McpPrincipalAccess]:
    rows = list(
        (
            await session.exec(
                select(McpToolPrincipalLink).where(
                    McpToolPrincipalLink.tool_id == tool_id,
                    McpToolPrincipalLink.deleted_at.is_(None),
                )
            )
        ).all()
    )
    if not rows:
        return []
    principal_ids = {row.principal_id for row in rows}
    principals = (
        await session.exec(
            select(Principal).where(col(Principal.id).in_(principal_ids))
        )
    ).all()
    by_id = {p.id: p for p in principals}
    out: List[McpPrincipalAccess] = []
    for row in rows:
        principal = by_id.get(row.principal_id)
        out.append(
            McpPrincipalAccess(
                principal_type=(principal.kind if principal else PrincipalType.USER),
                principal_id=row.principal_id,
                principal_name=principal.name if principal else None,
                principal_display_name=(principal.display_name if principal else None),
            )
        )
    return out


async def replace_tool_principals(
    session: AsyncSession, tool_id: int, principal_ids: List[int]
) -> None:
    desired = set(principal_ids)
    existing = list(
        (
            await session.exec(
                select(McpToolPrincipalLink).where(
                    McpToolPrincipalLink.tool_id == tool_id,
                    McpToolPrincipalLink.deleted_at.is_(None),
                )
            )
        ).all()
    )
    existing_by_principal = {row.principal_id: row for row in existing}
    for principal_id, row in existing_by_principal.items():
        if principal_id not in desired:
            await session.delete(row)
    for principal_id in desired:
        if principal_id in existing_by_principal:
            continue
        session.add(McpToolPrincipalLink(tool_id=tool_id, principal_id=principal_id))


async def expand_grant_user_ids(
    session: AsyncSession, principal_ids: List[int]
) -> List[int]:
    """Flatten grant principals (USER / GROUP / ORG) to the user ids they cover.

    The mcp-provider plugin parses the caller's user id out of the
    ``gpustack-{id}`` consumer and matches it against the rendered ``users``
    list, so grants are expanded to users here rather than evaluated at the
    edge. A GROUP / ORG expands to its member users, one group hop deep to
    mirror the consumption rule's membership closure.
    """
    ids = set(principal_ids)
    if not ids:
        return []
    principals = (
        await session.exec(
            select(Principal).where(
                col(Principal.id).in_(ids), Principal.deleted_at.is_(None)
            )
        )
    ).all()
    user_ids: Set[int] = set()
    pending: Set[int] = set()
    for principal in principals:
        if principal.kind == PrincipalType.USER:
            user_ids.add(principal.id)
        elif principal.kind in (PrincipalType.GROUP, PrincipalType.ORG):
            pending.add(principal.id)
    seen_groups: Set[int] = set()
    while pending:
        members = (
            await session.exec(
                select(PrincipalMembership.member_principal_id).where(
                    col(PrincipalMembership.parent_principal_id).in_(pending),
                    PrincipalMembership.deleted_at.is_(None),
                )
            )
        ).all()
        member_ids = set(members)
        if not member_ids:
            break
        member_principals = (
            await session.exec(
                select(Principal).where(
                    col(Principal.id).in_(member_ids),
                    Principal.deleted_at.is_(None),
                )
            )
        ).all()
        next_pending: Set[int] = set()
        for member in member_principals:
            if member.kind == PrincipalType.USER:
                user_ids.add(member.id)
            elif member.kind == PrincipalType.GROUP and member.id not in seen_groups:
                seen_groups.add(member.id)
                next_pending.add(member.id)
        pending = next_pending
    return sorted(user_ids)


async def platform_admin_user_ids(session: AsyncSession) -> List[int]:
    """The user ids the gateway must admit on every granted tool.

    The plugin matches the caller's user id against the rendered ``users``
    list, so platform admins have to appear there explicitly rather than
    relying on the management-plane admin bypass.
    """
    rows = (
        await session.exec(
            select(Principal.id).where(
                Principal.is_admin.is_(True),
                Principal.deleted_at.is_(None),
            )
        )
    ).all()
    return sorted(rows)


async def provider_tool_table(
    session: AsyncSession, server: McpServer
) -> List[Dict[str, Any]]:
    """The server's governed tools as the mcp-provider CR renders them.

    Each entry carries the tool's name, enabled flag, effective policy (its
    override, else the provider's) and, for ``allowed_principals``, the granted
    user ids. The plugin denies a tool that is absent or disabled, so a
    not-yet-approved tool never reaches the upstream. A delegated server
    renders no table: its rows are the hub's listing, and the edge passes the
    call through to the server that authorizes it.
    """
    from gpustack.schemas.mcp_servers import McpServerPrincipalLink

    if server.authz == McpServerAuthzEnum.DELEGATED:
        return []
    tools = (
        await session.exec(
            select(McpTool).where(
                McpTool.mcp_server_id == server.id,
                McpTool.deleted_at.is_(None),
            )
        )
    ).all()
    if not tools:
        return []
    # One round trip for every tool that carries its own grant set: the
    # provider table is rebuilt on each reconcile, and a per-tool SELECT made
    # that O(tools) queries for a server with many restricted tools.
    overridden_ids = [
        tool.id
        for tool in tools
        if tool.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    ]
    grants_by_tool: Dict[int, List[int]] = {}
    if overridden_ids:
        links = (
            await session.exec(
                select(McpToolPrincipalLink).where(
                    col(McpToolPrincipalLink.tool_id).in_(overridden_ids),
                    McpToolPrincipalLink.deleted_at.is_(None),
                )
            )
        ).all()
        for link in links:
            grants_by_tool.setdefault(link.tool_id, []).append(link.principal_id)
    server_grants: Optional[List[int]] = None
    admin_ids: Optional[List[int]] = None
    expanded_grants: Dict[Tuple[int, ...], List[int]] = {}
    table: List[Dict[str, Any]] = []
    for tool in tools:
        policy = effective_tool_policy(tool, server)
        users: List[int] = []
        if policy == AccessPolicyEnum.ALLOWED_PRINCIPALS:
            if tool.access_policy is not None:
                grant_ids = grants_by_tool.get(tool.id, [])
            else:
                if server_grants is None:
                    server_grants = [
                        row.principal_id
                        for row in (
                            await session.exec(
                                select(McpServerPrincipalLink).where(
                                    McpServerPrincipalLink.mcp_server_id == server.id,
                                    McpServerPrincipalLink.deleted_at.is_(None),
                                )
                            )
                        ).all()
                    ]
                grant_ids = server_grants
            # Tools that share a grant set share its user expansion too.
            key = tuple(sorted(set(grant_ids)))
            if key not in expanded_grants:
                expanded_grants[key] = await expand_grant_user_ids(session, grant_ids)
            users = expanded_grants[key]
            if admin_ids is None:
                admin_ids = await platform_admin_user_ids(session)
            users = sorted(set(users) | set(admin_ids))
        table.append(
            {
                "name": tool.name,
                "enabled": tool.enabled,
                "policy": policy.value,
                "users": users,
            }
        )
    return table


def queue_server_gateway_refresh(session: AsyncSession, server: McpServer) -> None:
    """Signal the gateway controller to re-render this server's provider rule.

    A tool write changes the mcp-provider tools table but does not itself emit
    a server event, so the catalog edit would otherwise wait for the periodic
    resync. Queueing a server UPDATED event on the same session publishes it
    right after commit, and the controller's reconcile re-renders only the
    artifacts that actually changed.
    """
    McpServer._publish_event_after_commit(session, EventType.UPDATED, server)
