import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from fastapi import APIRouter, Depends, Request
from sqlalchemy import false
from sqlmodel import col, or_, select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.exc import IntegrityError, StatementError

from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    HTTPException,
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.management_audit import ManagementAudit
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    assert_resource_visible,
    require_org_role,
    tenant_list_conditions,
)
from gpustack.schemas.common import PaginatedList
from gpustack.schemas.mcp_servers import (
    McpAuthorizationList,
    McpAuthorizationUpdate,
    McpClientConfig,
    McpPrincipalAccess,
    McpProbeRequest,
    McpProbeResult,
    McpServer,
    McpServerCreate,
    McpServerListParams,
    McpServerPrincipalLink,
    McpServerPublic,
    McpServerStateEnum,
    McpServerUpdate,
    McpServersPublic,
    McpToolInfo,
    McpToolsDiscoverResult,
    mask_mcp_server_auth,
    merge_mcp_server_auth,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    platform_principal_id,
)
from gpustack.schemas.users import User
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.mcp_client import (
    DiscoveredTool,
    McpClientError,
    McpUpstreamAuth,
    discover_tools,
)

logger = logging.getLogger(__name__)

router = APIRouter()
my_mcp_servers_router = APIRouter()

_write_gate = [Depends(require_org_role(OrgRole.OWNER))]


def _upstream_auth(server: McpServer) -> McpUpstreamAuth:
    auth = server.auth or {}
    return McpUpstreamAuth(
        type=str(auth.get("type") or "none"),
        token=auth.get("token"),
        username=auth.get("username"),
        password=auth.get("password"),
        headers=auth.get("headers"),
    )


async def _owner_names(session: AsyncSession, owner_ids: Set[int]) -> Dict[int, str]:
    if not owner_ids:
        return {}
    rows = (
        await session.exec(select(Principal).where(col(Principal.id).in_(owner_ids)))
    ).all()
    return {p.id: (p.name or "default") for p in rows}


def _to_public(server: McpServer, owner_names: Dict[int, str]) -> McpServerPublic:
    data = server.model_dump()
    data["auth"] = mask_mcp_server_auth(server.auth)
    owner_name = owner_names.get(server.owner_principal_id, "default")
    data["path"] = f"/mcp/{owner_name}/{server.slug}"
    return McpServerPublic.model_validate(data)


@router.get("", response_model=McpServersPublic, response_model_exclude_none=True)
async def get_mcp_servers(
    ctx: TenantContextDep,
    params: McpServerListParams = Depends(),
    search: Optional[str] = None,
    name: Optional[str] = None,
    slug: Optional[str] = None,
    enabled: Optional[bool] = None,
    state: Optional[McpServerStateEnum] = None,
):
    """List the caller's MCP servers.

    Tenant-scoped by owner Org: a member sees the Org's servers, a platform
    admin in All mode sees every one. An ``allowed_principals`` server is
    visible to the Org that owns it; per-user grants gate the data plane, not
    this management view.
    """
    fields: Dict[str, Any] = {}
    if name:
        fields["name"] = name
    if slug:
        fields["slug"] = slug
    if enabled is not None:
        fields["enabled"] = enabled
    if state is not None:
        fields["state"] = state
    fuzzy_fields: Dict[str, Any] = {}
    if search:
        fuzzy_fields = {"name": search, "slug": search}

    async with async_session() as session:
        extra_conditions = list(tenant_list_conditions(ctx, McpServer))
        result = await McpServer.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            page=params.page,
            per_page=params.perPage,
            order_by=params.order_by,
            extra_conditions=extra_conditions,
        )
        owner_names = await _owner_names(
            session, {s.owner_principal_id for s in result.items}
        )
        items = [_to_public(s, owner_names) for s in result.items]
    return McpServersPublic(pagination=result.pagination, items=items)


async def _paginated_my_mcp_servers(
    session: AsyncSession,
    ctx: TenantContext,
    params: McpServerListParams,
    search: Optional[str],
) -> PaginatedList:
    """The consumption list query, kept separate from the HTTP handler."""
    fuzzy_fields: Dict[str, Any] = {}
    if search:
        fuzzy_fields = {"name": search, "slug": search}
    extra_conditions = await _consumption_conditions(session, ctx)
    return await McpServer.paginated_by_query(
        session=session,
        fuzzy_fields=fuzzy_fields,
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by,
        extra_conditions=extra_conditions,
    )


@my_mcp_servers_router.get(
    "", response_model=McpServersPublic, response_model_exclude_none=True
)
async def get_my_mcp_servers(
    ctx: TenantContextDep,
    params: McpServerListParams = Depends(),
    search: Optional[str] = None,
):
    """List the MCP servers the caller can use.

    The consumption counterpart of the management list: enabled servers
    whose policy is PUBLIC or AUTHED, plus ALLOWED_PRINCIPALS servers with a
    live grant naming the caller's user, a group they belong to, or their
    Org. A platform admin in All mode sees every enabled server; in act-as
    the grant lookup uses the acting Org only, which is what a member of
    that Org would see.
    """
    async with async_session() as session:
        result = await _paginated_my_mcp_servers(session, ctx, params, search)
        owner_names = await _owner_names(
            session, {s.owner_principal_id for s in result.items}
        )
        items = [_to_public(s, owner_names) for s in result.items]
    return McpServersPublic(pagination=result.pagination, items=items)


@my_mcp_servers_router.get(
    "/{id}",
    response_model=McpServerPublic,
    response_model_exclude_none=True,
)
async def get_my_mcp_server(session: SessionDep, ctx: TenantContextDep, id: int):
    """One server from the consumption view; 404 when the predicate denies it."""
    conditions = await _consumption_conditions(session, ctx)
    stmt = select(McpServer).where(McpServer.id == id, *conditions)
    server = (await session.exec(stmt)).first()
    if server is None:
        raise NotFoundException(message=f"MCP server {id} not found")
    owner_names = await _owner_names(session, {server.owner_principal_id})
    return _to_public(server, owner_names)


@router.post(
    "/probe",
    response_model=McpProbeResult,
    dependencies=_write_gate,
)
async def probe_mcp_server(input: McpProbeRequest):
    """Try ``initialize`` + ``tools/list`` against an unsaved endpoint.

    Uncached on purpose: this is the "test connection" button on a create
    form, and answering it from a 30-second-old cache would report a state
    the operator just changed away from.
    """
    auth = McpUpstreamAuth(
        type=input.auth.type.value if input.auth else "none",
        token=input.auth.token if input.auth else None,
        username=input.auth.username if input.auth else None,
        password=input.auth.password if input.auth else None,
        headers=input.auth.headers if input.auth else None,
    )
    try:
        result = await discover_tools(
            input.endpoint_url,
            input.transport.value,
            input.upstream_path,
            auth,
            use_cache=False,
        )
    except McpClientError as e:
        return McpProbeResult(
            reachable=False,
            transport=input.transport,
            message=str(e),
        )
    return McpProbeResult(
        reachable=True,
        transport=input.transport,
        tools=[_tool_info(tool) for tool in result.tools],
    )


@router.post(
    "",
    response_model=McpServerPublic,
    response_model_exclude_none=True,
    dependencies=_write_gate,
)
async def create_mcp_server(
    session: SessionDep,
    ctx: TenantContextDep,
    input: McpServerCreate,
    request: Request = None,
):
    with ManagementAudit(ctx, "mcp_server.create", request) as audit:
        target_org_id = ctx.current_principal_id or platform_principal_id()
        audit.bind_tenant(target_org_id)
        existing = await McpServer.one_by_fields(
            session,
            {
                "deleted_at": None,
                "slug": input.slug,
                "owner_principal_id": target_org_id,
            },
        )
        if existing:
            raise AlreadyExistsException(
                message=f"MCP server with slug '{input.slug}' already exists."
            )

        source = input.model_dump(exclude={"auth"})
        source["auth"] = merge_mcp_server_auth(None, input.auth)
        source["owner_principal_id"] = target_org_id

        # Same default as a model route: the platform Org keeps AUTHED, any
        # other Org gets ALLOWED_PRINCIPALS with itself granted. An explicit
        # policy always wins.
        is_platform_org = target_org_id == platform_principal_id()
        org_scoped_default = (
            not is_platform_org and "access_policy" not in input.model_fields_set
        )
        if org_scoped_default:
            source["access_policy"] = AccessPolicyEnum.ALLOWED_PRINCIPALS

        try:
            server = await McpServer.create(
                session=session, source=source, auto_commit=False
            )
            if org_scoped_default:
                session.add(
                    McpServerPrincipalLink(
                        mcp_server_id=server.id,
                        principal_id=target_org_id,
                    )
                )
            await session.commit()
            audit.record("committed", resource=server)
            await session.refresh(server)
            owner_names = await _owner_names(session, {server.owner_principal_id})
            return _to_public(server, owner_names)
        except IntegrityError:
            # Two creates with the same (owner, slug) can both miss the lookup
            # above; the database's constraint is the last word.
            await session.rollback()
            raise AlreadyExistsException(
                message=f"MCP server with slug '{input.slug}' already exists."
            ) from None
        except HTTPException:
            await session.rollback()
            raise
        except Exception as e:
            # Bound parameters carry the unmasked auth block, so the database
            # error is kept out of the response and out of the log.
            if isinstance(e, StatementError):
                e.hide_parameters = True
            logger.exception("Failed to create MCP server '%s'", input.name)
            await session.rollback()
            raise InternalServerErrorException(
                message=f"Failed to create MCP server '{input.name}'"
            ) from None


async def _visible_server(
    session: AsyncSession, ctx: TenantContext, server_id: int
) -> McpServer:
    server = await McpServer.one_by_id(session, server_id)
    assert_resource_visible(
        ctx, server, not_found_message=f"MCP server {server_id} not found"
    )
    return server


def _manages_server(ctx: TenantContext, server: McpServer) -> bool:
    """Whether the caller holds the management view's read access."""
    if ctx.is_platform_admin:
        return True
    return (
        ctx.current_principal_id is not None
        and server.owner_principal_id == ctx.current_principal_id
        and ctx.org_role == OrgRole.OWNER
    )


async def _matches_consumption_rule(
    session: AsyncSession, ctx: TenantContext, server: McpServer
) -> bool:
    """Single-row form of the consumption predicate."""
    conditions = await _consumption_conditions(session, ctx)
    stmt = select(McpServer.id).where(McpServer.id == server.id, *conditions)
    return (await session.exec(stmt)).first() is not None


async def _readable_server(
    session: AsyncSession, ctx: TenantContext, server_id: int
) -> McpServer:
    """A server the caller may read on the management router.

    Managers keep the management view: a platform admin or the owning Org's
    OWNER reads the row even when it is disabled or has no grant. Everyone
    else is held to the consumption rule (enabled and callable), and a miss
    is reported exactly like an unknown id.
    """
    server = await McpServer.one_by_id(session, server_id)
    if server is None:
        raise NotFoundException(message=f"MCP server {server_id} not found")
    if _manages_server(ctx, server):
        assert_resource_visible(
            ctx, server, not_found_message=f"MCP server {server_id} not found"
        )
        return server
    if not await _matches_consumption_rule(session, ctx, server):
        raise NotFoundException(message=f"MCP server {server_id} not found")
    return server


@router.get(
    "/{id}",
    response_model=McpServerPublic,
    response_model_exclude_none=True,
)
async def get_mcp_server(session: SessionDep, ctx: TenantContextDep, id: int):
    server = await _readable_server(session, ctx, id)
    owner_names = await _owner_names(session, {server.owner_principal_id})
    return _to_public(server, owner_names)


@router.put(
    "/{id}",
    response_model=McpServerPublic,
    response_model_exclude_none=True,
    dependencies=_write_gate,
)
async def update_mcp_server(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: McpServerUpdate,
    request: Request = None,
):
    with ManagementAudit(ctx, "mcp_server.update", request, id) as audit:
        server = await _visible_server(session, ctx, id)
        assert_org_owned_writable(ctx, server, resource_label="MCP server")
        audit.bind_owner(server)
        data = input.model_dump(exclude_unset=True, exclude={"auth"})
        # slug is deliberately absent from the update model: it is the public
        # path, so changing it would break every client that already points
        # at the server. Renaming means delete and recreate.
        if "auth" in input.model_fields_set:
            data["auth"] = merge_mcp_server_auth(server.auth, input.auth)
        # A connection-affecting edit invalidates whatever the last discovery
        # pass concluded; the controller clears PENDING on its next pass.
        connection_fields = {"endpoint_url", "transport", "upstream_path", "auth"}
        if connection_fields & set(data):
            data["state"] = McpServerStateEnum.PENDING
            data["state_message"] = None
        try:
            await server.update(session, source=data)
            audit.record("committed", resource=server)
            await session.refresh(server)
            owner_names = await _owner_names(session, {server.owner_principal_id})
            return _to_public(server, owner_names)
        except Exception as e:
            if isinstance(e, StatementError):
                e.hide_parameters = True
            logger.exception("Failed to update MCP server %s", id)
            await session.rollback()
            raise InternalServerErrorException(
                message=f"Failed to update MCP server {id}"
            ) from None


@router.delete("/{id}", dependencies=_write_gate)
async def delete_mcp_server(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request = None,
):
    with ManagementAudit(ctx, "mcp_server.delete", request, id) as audit:
        server = await _visible_server(session, ctx, id)
        assert_org_owned_writable(ctx, server, resource_label="MCP server")
        audit.bind_owner(server)
        try:
            await server.delete(session)
            audit.record("committed", resource=server)
        except Exception as e:
            await session.rollback()
            raise InternalServerErrorException(f"Failed to delete MCP server {id}: {e}")


async def _list_server_principals(
    session: AsyncSession, server_id: int
) -> List[McpPrincipalAccess]:
    rows = list(
        (
            await session.exec(
                select(McpServerPrincipalLink).where(
                    McpServerPrincipalLink.mcp_server_id == server_id,
                    McpServerPrincipalLink.deleted_at.is_(None),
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


async def _validate_principals(session: AsyncSession, refs) -> None:
    for ref in refs:
        target = await Principal.one_by_id(session, ref.principal_id)
        if not target or target.deleted_at is not None:
            raise BadRequestException(message=f"Principal {ref.principal_id} not found")
        if target.kind != ref.principal_type:
            raise BadRequestException(
                message=(
                    f"Principal {ref.principal_id} is a {target.kind.value}, "
                    f"not a {ref.principal_type.value}"
                )
            )


async def _replace_server_principals(
    session: AsyncSession, server_id: int, principal_ids: List[int]
) -> None:
    desired = set(principal_ids)
    existing = list(
        (
            await session.exec(
                select(McpServerPrincipalLink).where(
                    McpServerPrincipalLink.mcp_server_id == server_id,
                    McpServerPrincipalLink.deleted_at.is_(None),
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
        session.add(
            McpServerPrincipalLink(mcp_server_id=server_id, principal_id=principal_id)
        )


@router.get(
    "/{id}/access",
    response_model=McpAuthorizationList,
    dependencies=_write_gate,
)
async def get_mcp_server_access(session: SessionDep, ctx: TenantContextDep, id: int):
    server = await _visible_server(session, ctx, id)
    return McpAuthorizationList(
        access_policy=server.access_policy,
        principals=await _list_server_principals(session, id),
    )


@router.put(
    "/{id}/access",
    response_model=McpAuthorizationList,
    dependencies=_write_gate,
)
async def update_mcp_server_access(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    access_request: McpAuthorizationUpdate,
    request: Request = None,
):
    with ManagementAudit(ctx, "mcp_server.set_access", request, id) as audit:
        server = await _visible_server(session, ctx, id)
        assert_org_owned_writable(ctx, server, resource_label="MCP server")
        audit.bind_owner(server)
        if access_request.principals is not None:
            await _validate_principals(session, access_request.principals)
        try:
            source: Dict[str, Any] = {}
            if (
                access_request.access_policy is not None
                and access_request.access_policy != server.access_policy
            ):
                source["access_policy"] = access_request.access_policy
            # Through ActiveRecord so the commit publishes an update event:
            # assigning the column directly and committing would only reach
            # the auth reconciler on its periodic pass, which is the wrong
            # direction for a tightening such as PUBLIC -> ALLOWED_PRINCIPALS.
            await server.update(session, source=source, auto_commit=False)
            if access_request.principals is not None:
                await _replace_server_principals(
                    session, id, [p.principal_id for p in access_request.principals]
                )
            await session.commit()
            audit.record("committed", resource=server)
        except Exception as e:
            if isinstance(e, StatementError):
                e.hide_parameters = True
            logger.exception("Failed to set access on MCP server %s", id)
            await session.rollback()
            raise InternalServerErrorException(
                message="Failed to set MCP server access"
            ) from None
        return McpAuthorizationList(
            access_policy=server.access_policy,
            principals=await _list_server_principals(session, id),
        )


def _tool_info(tool: DiscoveredTool) -> McpToolInfo:
    return McpToolInfo(
        name=tool.name,
        description=tool.description,
        inputSchema=tool.input_schema,
    )


async def _record_discovery(
    server: McpServer,
    state: McpServerStateEnum,
    message: Optional[str],
) -> None:
    """Persist a discovery attempt's outcome without touching anything else."""
    try:
        async with async_session() as session:
            fresh = await McpServer.one_by_id(session, server.id)
            if fresh is None or fresh.deleted_at is not None:
                return
            fresh.state = state
            fresh.state_message = message
            fresh.last_checked_at = datetime.now(timezone.utc).replace(tzinfo=None)
            await fresh.update(session, auto_commit=False)
            await session.commit()
    except Exception as e:
        logger.warning(
            "Could not record discovery state for MCP server %s: %s", server.id, e
        )


@router.post("/{id}/tools/discover", response_model=McpToolsDiscoverResult)
async def discover_mcp_server_tools(
    session: SessionDep, ctx: TenantContextDep, id: int
):
    """Fetch ``tools/list`` live from the upstream server.

    Nothing is stored but the outcome: tools are not a database concern, and
    a 30-second in-memory cache keeps a detail page from becoming a probe
    loop. A failed attempt is a 200 with ``state=unreachable`` so the page can
    show it inline with a retry, not an error toast over an empty panel.
    """
    server = await _readable_server(session, ctx, id)
    try:
        result = await discover_tools(
            server.endpoint_url,
            server.transport.value,
            server.upstream_path,
            _upstream_auth(server),
        )
    except McpClientError as e:
        await _record_discovery(server, McpServerStateEnum.UNREACHABLE, str(e))
        return McpToolsDiscoverResult(
            tools=[],
            state=McpServerStateEnum.UNREACHABLE,
            state_message=str(e),
        )
    await _record_discovery(server, McpServerStateEnum.READY, None)
    return McpToolsDiscoverResult(
        tools=[_tool_info(tool) for tool in result.tools],
        state=McpServerStateEnum.READY,
    )


def _client_configs(base_url: str, server: McpServer, path: str) -> Dict[str, str]:
    """Ready-to-paste configs for Claude, Codex and Cursor.

    The key is a placeholder in all three: the server never hands back a
    credential, and the gateway adds the upstream one itself. Claude's config
    distinguishes SSE from Streamable HTTP because the client does; Codex and
    Cursor speak Streamable HTTP only, so an SSE server is not offered to
    them.
    """
    url = f"{base_url}{path}"
    name = server.slug
    transport = server.transport.value
    key = "YOUR_GPUSTACK_API_KEY"
    claude_type = "sse" if transport == "sse" else "http"
    claude = {
        "mcpServers": {
            name: {
                "type": claude_type,
                "url": url,
                "headers": {"Authorization": f"Bearer {key}"},
            }
        }
    }
    codex = (
        f"[mcp_servers.{name}]\n"
        f'url = "{url}"\n'
        f'http_headers = {{ Authorization = "Bearer {key}" }}\n'
    )
    cursor = {
        "mcpServers": {
            name: {
                "url": url,
                "headers": {"Authorization": f"Bearer {key}"},
            }
        }
    }
    if transport == "sse":
        # Codex and Cursor speak Streamable HTTP; an SSE-only server has no
        # config to offer them, and an empty block says so explicitly.
        codex = f"# {name} is an SSE MCP server; Codex supports Streamable HTTP only.\n"
        cursor = {"mcpServers": {}}
    return {
        "claude": json.dumps(claude, indent=2),
        "codex": codex,
        "cursor": json.dumps(cursor, indent=2),
    }


@router.get("/{id}/client-config", response_model=McpClientConfig)
async def get_mcp_server_client_config(
    session: SessionDep, ctx: TenantContextDep, id: int, request: Request
):
    server = await _readable_server(session, ctx, id)
    owner_names = await _owner_names(session, {server.owner_principal_id})
    path = f"/mcp/{owner_names.get(server.owner_principal_id, 'default')}/{server.slug}"
    base_url = str(request.base_url).rstrip("/")
    configs = _client_configs(base_url, server, path)
    return McpClientConfig(path=path, **configs)


async def mcp_server_allowed_for_user(
    session: AsyncSession, server: McpServer, user: Optional[User]
) -> bool:
    """The data-plane authorization check for one MCP server.

    Mirrors the model-route semantics: PUBLIC admits anyone, AUTHED admits
    any authenticated caller, and ALLOWED_PRINCIPALS turns on the grant rows.
    A platform admin is admitted everywhere.
    """
    if server.access_policy == AccessPolicyEnum.PUBLIC:
        return True
    if user is None:
        return False
    if user.is_admin:
        return True
    if server.access_policy == AccessPolicyEnum.AUTHED:
        return True
    rows = list(
        (
            await session.exec(
                select(McpServerPrincipalLink.principal_id).where(
                    McpServerPrincipalLink.mcp_server_id == server.id,
                    McpServerPrincipalLink.deleted_at.is_(None),
                )
            )
        ).all()
    )
    if not rows:
        return False
    granted = set(rows)
    caller_ids = await _user_principal_ids(session, user.id)
    return bool(granted & caller_ids)


async def _consumption_principal_ids(
    session: AsyncSession, ctx: TenantContext
) -> Set[int]:
    """The principal ids whose grants count for this caller.

    A non-admin uses the data-plane closure (user, groups, Orgs, one hop).
    An admin acting as an Org uses that Org's id only, so the view matches
    what a member of the Org sees rather than the admin's own grants.
    """
    if ctx.is_platform_admin:
        if ctx.current_principal_id is None:
            return set()
        return {ctx.current_principal_id}
    return await _user_principal_ids(session, ctx.user.id)


async def _consumption_conditions(
    session: AsyncSession, ctx: TenantContext
) -> List[Any]:
    """SQL conditions admitting the servers the caller may use.

    The one definition of the consumption rule, shared by the list query and
    the single-row checks. Rows must be live and enabled for every caller;
    the policy filter is the SQL mirror of ``mcp_server_allowed_for_user``.
    """
    conditions: List[Any] = [
        McpServer.deleted_at.is_(None),
        col(McpServer.enabled).is_(True),
    ]
    if ctx.is_platform_admin and ctx.current_principal_id is None:
        return conditions
    caller_ids = await _consumption_principal_ids(session, ctx)
    if not caller_ids:
        conditions.append(false())
        return conditions
    grant_exists = (
        select(McpServerPrincipalLink.id)
        .where(
            McpServerPrincipalLink.mcp_server_id == McpServer.id,
            McpServerPrincipalLink.principal_id.in_(tuple(sorted(caller_ids))),
            McpServerPrincipalLink.deleted_at.is_(None),
        )
        .exists()
    )
    conditions.append(
        or_(
            col(McpServer.access_policy).in_(
                (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED)
            ),
            grant_exists,
        )
    )
    return conditions


async def _user_principal_ids(session: AsyncSession, user_id: int) -> Set[int]:
    """The user plus every Org and Group it belongs to, one group hop deep."""
    ids: Set[int] = {user_id}
    direct = (
        await session.exec(
            select(PrincipalMembership.parent_principal_id).where(
                PrincipalMembership.member_principal_id == user_id,
                PrincipalMembership.deleted_at.is_(None),
            )
        )
    ).all()
    parents = set(direct)
    ids.update(parents)
    if parents:
        via_group = (
            await session.exec(
                select(PrincipalMembership.parent_principal_id).where(
                    col(PrincipalMembership.member_principal_id).in_(parents),
                    PrincipalMembership.deleted_at.is_(None),
                )
            )
        ).all()
        ids.update(via_group)
    return ids
