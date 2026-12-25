"""Governance for the MCP tool catalog: sync, access evaluation, tenant scoping.

A tool is governed separately from its provider but never escapes it. The
provider gate (the ``/my-mcp-servers`` consumption predicate) runs first; a tool
then adds its own ``enabled`` flag and an optional policy override. Inheriting
(``access_policy`` NULL) means "exactly the provider's access"; an override is
evaluated against the tool's own grants and can only narrow what the provider
already admits.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from sqlmodel import col, or_, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.api.tenant import TenantContext, tenant_list_conditions
from gpustack.schemas.mcp_servers import (
    McpPrincipalAccess,
    McpServer,
    McpServerStateEnum,
    McpTool,
    McpToolInfo,
    McpToolMember,
    McpToolPrincipalLink,
    McpToolPublic,
    McpToolSyncResult,
    compute_mcp_tool_schema_hash,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import (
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


def effective_tool_policy(tool: McpTool, server: McpServer) -> AccessPolicyEnum:
    """The policy actually evaluated for a tool: its override, else the provider's."""
    return (
        tool.access_policy if tool.access_policy is not None else server.access_policy
    )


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
    naming the caller when it overrides to ALLOWED_PRINCIPALS.
    """
    from gpustack.routes.mcp_servers import (
        _consumption_conditions,
        _consumption_principal_ids,
    )

    server_conditions = await _consumption_conditions(session, ctx)
    visible_servers = select(McpServer.id).where(*server_conditions)
    conditions: List[Any] = [
        McpTool.deleted_at.is_(None),
        col(McpTool.enabled).is_(True),
        col(McpTool.mcp_server_id).in_(visible_servers),
    ]
    if ctx.is_platform_admin and ctx.current_principal_id is None:
        return conditions
    caller_ids = await _consumption_principal_ids(session, ctx)
    if not caller_ids:
        conditions.append(col(McpTool.access_policy).is_(None))
        return conditions
    tool_grant_exists = (
        select(McpToolPrincipalLink.id)
        .where(
            McpToolPrincipalLink.tool_id == McpTool.id,
            McpToolPrincipalLink.principal_id.in_(tuple(sorted(caller_ids))),
            McpToolPrincipalLink.deleted_at.is_(None),
        )
        .exists()
    )
    conditions.append(
        or_(
            col(McpTool.access_policy).is_(None),
            col(McpTool.access_policy).in_(
                (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED)
            ),
            tool_grant_exists,
        )
    )
    return conditions


async def sync_mcp_tools(
    session: AsyncSession, server: McpServer, dry_run: bool
) -> McpToolSyncResult:
    """Reconcile the catalog against a live ``tools/list``.

    A dry_run only reports the diff and writes nothing. An apply adds new tools
    disabled, refreshes the snapshot of changed tools while keeping their
    governance state, and marks vanished tools disabled rather than deleting
    them, so the row survives for audit.
    """
    if server.builtin:
        raise BadRequestException(
            message="The built-in MCP server's tools are managed in code"
        )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        result = await discover_tools(
            server.endpoint_url,
            server.transport.value,
            server.upstream_path,
            _upstream_auth(server),
            use_cache=False,
        )
    except McpClientError as e:
        if not dry_run:
            server.state = McpServerStateEnum.UNREACHABLE
            server.state_message = str(e)
            server.last_checked_at = now
            session.add(server)
            await session.commit()
        return McpToolSyncResult(
            dry_run=dry_run,
            state=McpServerStateEnum.UNREACHABLE,
            state_message=str(e),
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
                session.add(
                    McpTool(
                        mcp_server_id=server.id,
                        name=name,
                        description=tool.description,
                        input_schema=tool.input_schema,
                        enabled=False,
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

    if not dry_run:
        # Learned from the initialize response; an apply persists it with the
        # rest of the reconcile, a dry run only reports it in the result.
        server.session_required = result.session_required
        server.protocol_version = result.protocol_version
        server.state = McpServerStateEnum.READY
        server.state_message = None
        server.last_checked_at = now
        session.add(server)
        queue_server_gateway_refresh(session, server)
        await session.commit()

    return McpToolSyncResult(
        dry_run=dry_run,
        state=McpServerStateEnum.READY,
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

    A server opts into the hub with ``hub_enabled``; its tools must still pass
    the consumption rule and be enabled. A tool can therefore be callable on
    its provider's own path without being aggregated into the hub. Returns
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
                col(McpServer.hub_enabled).is_(True),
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
    not-yet-approved tool never reaches the upstream.
    """
    from gpustack.schemas.mcp_servers import McpServerPrincipalLink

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
    server_grants: Optional[List[int]] = None
    admin_ids: Optional[List[int]] = None
    table: List[Dict[str, Any]] = []
    for tool in tools:
        policy = effective_tool_policy(tool, server)
        users: List[int] = []
        if policy == AccessPolicyEnum.ALLOWED_PRINCIPALS:
            if tool.access_policy is not None:
                grant_ids = [
                    row.principal_id
                    for row in (
                        await session.exec(
                            select(McpToolPrincipalLink).where(
                                McpToolPrincipalLink.tool_id == tool.id,
                                McpToolPrincipalLink.deleted_at.is_(None),
                            )
                        )
                    ).all()
                ]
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
            users = await expand_grant_user_ids(session, grant_ids)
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
