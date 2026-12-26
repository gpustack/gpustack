import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import false
from sqlmodel import col, or_, select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.exc import IntegrityError, StatementError

from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    HTTPException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.management_audit import ManagementAudit
from gpustack.api.streaming import tenant_streaming
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    assert_resource_visible,
    require_org_role,
    tenant_list_conditions,
)
from gpustack.config.config import get_global_config
from gpustack.schemas.common import PaginatedList
from gpustack.schemas.mcp_servers import (
    SECRET_MASK,
    McpAuthorizationList,
    McpAuthorizationUpdate,
    McpClientConfig,
    McpPrincipalAccess,
    McpProbeRequest,
    McpProbeResult,
    McpPrincipalRef,
    McpServerAuth,
    McpServer,
    McpServerCreate,
    McpServerListParams,
    McpServerMember,
    McpServerMembers,
    McpServerPrincipalLink,
    McpServerPublic,
    McpToolCallRequest,
    McpToolCallResult,
    McpServerStateEnum,
    McpServerUpdate,
    McpServersPublic,
    McpTool,
    McpToolInfo,
    McpToolListParams,
    McpToolsDiscoverResult,
    McpToolsPublic,
    McpToolSyncRequest,
    McpToolSyncResult,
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
from gpustack.server.bus import Event, EventType
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.mcp_client import (
    DiscoveredTool,
    McpClientError,
    McpUpstreamAuth,
    call_tool,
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
    # The built-in assistant is served at its own public path; every other
    # server is addressed by owner and slug.
    data["path"] = "/mcp" if server.builtin else f"/mcp/{owner_name}/{server.slug}"
    return McpServerPublic.model_validate(data)


def _has_masked_secret(auth: Optional[McpServerAuth]) -> bool:
    """Whether the request's auth block carries the update placeholder.

    ``merge_mcp_server_auth`` resolves ``********`` against the stored value,
    so the request has to be inspected before the merge: afterwards a masked
    secret is indistinguishable from a re-entered one.
    """
    if auth is None:
        return False
    if SECRET_MASK in (auth.token, auth.password):
        return True
    return bool(auth.headers) and SECRET_MASK in auth.headers.values()


def _to_member(server: McpServer, owner_names: Dict[int, str]) -> McpServerMember:
    """Project a server for a caller who may use it, not manage it.

    The endpoint, transport, policy and credential block are management
    facts; a consumer needs the public path and the operational state.
    """
    owner_name = owner_names.get(server.owner_principal_id, "default")
    return McpServerMember(
        id=server.id,
        slug=server.slug,
        name=server.name,
        display_name=server.display_name,
        description=server.description,
        path="/mcp" if server.builtin else f"/mcp/{owner_name}/{server.slug}",
        enabled=server.enabled,
        hub_enabled=server.hub_enabled,
        state=server.state,
        state_message=server.state_message,
        last_checked_at=server.last_checked_at,
        created_at=server.created_at,
    )


async def _mcp_server_public_event(event: Event) -> None:
    """Project a watch event to the same public shape as the REST list.

    The raw row carries the unmasked upstream credential and no derived path,
    so mask the auth block and assemble the public path here (``/mcp`` for the
    built-in assistant, ``/mcp/{owner_name}/{slug}`` otherwise). The
    projection is caller-independent but redacts a secret, so it is never
    frame-cached. The raw change history can also carry the credential: keep
    only public fields and mask ``auth`` wherever it appears.
    """
    if event.type == EventType.DELETED:
        return
    server = event.data
    if not isinstance(server, McpServerPublic):
        return
    server.auth = mask_mcp_server_auth(server.auth)
    owner_name = "default"
    if server.owner_principal_id is not None:
        async with async_session() as session:
            names = await _owner_names(session, {server.owner_principal_id})
        owner_name = names.get(server.owner_principal_id, "default")
    server.path = "/mcp" if server.builtin else f"/mcp/{owner_name}/{server.slug}"
    event.changed_fields = {
        key: (mask_mcp_server_auth(value) if key == "auth" else value)
        for key, value in (event.changed_fields or {}).items()
        if key in McpServerPublic.model_fields
    }


async def _auto_sync_tools(server_id: int) -> None:
    """Seed a freshly created server's governed catalog, best-effort.

    Runs in its own session so an unreachable upstream or a sync error can
    never fail the create. Tools land disabled — nothing reaches the hub until
    an admin enables them — so this only makes the catalog visible right away;
    it grants no access.
    """
    from gpustack.server.mcp_tool_service import sync_mcp_tools

    try:
        async with async_session() as session:
            server = await McpServer.one_by_id(session, server_id)
            if server is None or server.builtin or server.deleted_at is not None:
                return
            await sync_mcp_tools(session, server, dry_run=False)
    except Exception as e:
        logger.warning("Could not auto-sync tools for MCP server %s: %s", server_id, e)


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

    if params.watch:
        # Event-driven like every other resource list: replay the live rows,
        # then stream bus events instead of polling. The default owner-scoped
        # visibility mirrors tenant_list_conditions; the transform derives the
        # public path and masks the credential to match the REST projection.
        return StreamingResponse(
            tenant_streaming(
                McpServer,
                ctx,
                fields={**fields, "deleted_at": None},
                fuzzy_fields=fuzzy_fields,
                event_transform=_mcp_server_public_event,
            ),
            media_type="text/event-stream",
        )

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
    "", response_model=McpServerMembers, response_model_exclude_none=True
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
        items = [_to_member(s, owner_names) for s in result.items]
    return McpServerMembers(pagination=result.pagination, items=items)


@my_mcp_servers_router.get(
    "/{id}",
    response_model=McpServerMember,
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
    return _to_member(server, owner_names)


@router.post(
    "/probe",
    response_model=McpProbeResult,
    dependencies=_write_gate,
)
async def probe_mcp_server(
    session: SessionDep,
    ctx: TenantContextDep,
    input: McpProbeRequest,
    request: Request,
):
    """Try ``initialize`` + ``tools/list`` against an unsaved endpoint.

    Uncached on purpose: this is the "test connection" button on a create
    form, and answering it from a 30-second-old cache would report a state
    the operator just changed away from. Audited because it sends the
    platform's stored credentials to an operator-supplied address; the event
    records the actor and outcome, never the credentials or the URL.
    """
    with ManagementAudit(ctx, "mcp_server.probe", request) as audit:
        result = await _probe(input)
        audit.record("success" if result.reachable else "failed", status_code=200)
        return result


async def _probe(input: McpProbeRequest) -> McpProbeResult:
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
        session_required=result.session_required,
        protocol_version=result.protocol_version,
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

        source = input.model_dump(exclude={"auth", "principals"})
        source["auth"] = merge_mcp_server_auth(None, input.auth)
        source["owner_principal_id"] = target_org_id

        # An explicit grant list is stored exactly as sent and the policy
        # decides whether it is evaluated. Without one, only a USER creating
        # under ALLOWED_PRINCIPALS is granted, and never the Org itself.
        grant_ids: List[int] = []
        if input.principals is not None:
            await _validate_principals(session, input.principals)
            grant_ids = list(
                dict.fromkeys(ref.principal_id for ref in input.principals)
            )
        elif (
            source["access_policy"] == AccessPolicyEnum.ALLOWED_PRINCIPALS
            and ctx.user.kind == PrincipalType.USER
        ):
            grant_ids = [ctx.user.id]

        try:
            server = await McpServer.create(
                session=session, source=source, auto_commit=False
            )
            for principal_id in grant_ids:
                session.add(
                    McpServerPrincipalLink(
                        mcp_server_id=server.id, principal_id=principal_id
                    )
                )
            await session.commit()
            audit.record("committed", resource=server)
            # Seed the catalog so a freshly added server shows its tools at
            # once; best-effort and isolated, it never fails the create.
            await _auto_sync_tools(server.id)
            await session.refresh(server)
            owner_names = await _owner_names(session, {server.owner_principal_id})
            public = _to_public(server, owner_names)
            public.principals = [
                McpPrincipalRef(
                    principal_type=row.principal_type, principal_id=row.principal_id
                )
                for row in await _list_server_principals(session, server.id)
            ]
            return public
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


def _assert_not_builtin(server: McpServer) -> None:
    """A built-in server is platform-owned and immutable.

    The assistant is seeded by the platform and served in-process; letting a
    caller edit its endpoint or policy, or delete it, would break the built-in
    entry every client relies on. Refuse the write outright.
    """
    if server.builtin:
        raise BadRequestException(
            message="The built-in MCP server cannot be modified or deleted"
        )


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
        _assert_not_builtin(server)
        audit.bind_owner(server)
        data = input.model_dump(exclude_unset=True, exclude={"auth"})
        # A new address may be a different operator's server, so a stored
        # credential must never silently travel to it: the caller re-enters
        # the auth block in full. The same host keeps the old meaning of the
        # mask.
        stored_endpoint = getattr(server, "endpoint_url", None)
        endpoint_changed = (
            "endpoint_url" in input.model_fields_set
            and stored_endpoint is not None
            and input.endpoint_url != stored_endpoint
        )
        if endpoint_changed and (
            "auth" not in input.model_fields_set or _has_masked_secret(input.auth)
        ):
            raise InvalidException(
                message=(
                    "Changing endpoint_url requires re-entering the upstream "
                    "credentials; a masked secret cannot be reused at a new address"
                )
            )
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
        _assert_not_builtin(server)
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
        _assert_not_builtin(server)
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


async def _builtin_discover(ctx: TenantContext) -> List[McpToolInfo]:
    """The built-in assistant's tools, in-process.

    The assistant runs inside this server, so discovery does not dial an
    upstream (its endpoint URL is the server's own public path, which the
    control plane's SSRF guard would refuse). List the tools the caller's
    permission admits, exactly as the assistant's own ``tools/list`` does.
    """
    from gpustack.server.assistant_tools import (
        UI_ONLY_TOOLS,
        _TOOLS,
        _tool_permission_error,
        _tool_schema,
    )

    return [
        McpToolInfo(
            name=name,
            description=description,
            inputSchema=_tool_schema(arguments),
        )
        for name, (description, arguments) in _TOOLS.items()
        if name not in UI_ONLY_TOOLS and _tool_permission_error(ctx, name) is None
    ]


async def _builtin_call(
    request: Request, ctx: TenantContext, name: str, arguments: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Invoke a built-in assistant tool in-process, shaped as an MCP result."""
    from gpustack.server.assistant_tools import AssistantTools

    tools = AssistantTools(request, ctx)
    async with tools._platform_api() as api:
        result = await tools.call_stateless_tool(
            api, name, arguments or {}, doc_max_bytes=6144
        )
    return {
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
        "structuredContent": result,
        "isError": "error" in result,
    }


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
    session: SessionDep, ctx: TenantContextDep, id: int, request: Request
):
    """Fetch ``tools/list`` live from the upstream server.

    Nothing is stored but the outcome: tools are not a database concern, and
    a 30-second in-memory cache keeps a detail page from becoming a probe
    loop. A failed attempt is a 200 with ``state=unreachable`` so the page can
    show it inline with a retry, not an error toast over an empty panel.
    Audited: it connects to the upstream with the platform's credentials.
    """
    server = await _readable_server(session, ctx, id)
    with ManagementAudit(ctx, "mcp_server.discover_tools", request, id) as audit:
        audit.bind_owner(server)
        if server.builtin:
            tools = await _builtin_discover(ctx)
            audit.record("success", resource=server)
            return McpToolsDiscoverResult(tools=tools, state=McpServerStateEnum.READY)
        try:
            result = await discover_tools(
                server.endpoint_url,
                server.transport.value,
                server.upstream_path,
                _upstream_auth(server),
            )
        except McpClientError as e:
            await _record_discovery(server, McpServerStateEnum.UNREACHABLE, str(e))
            audit.record("failed", resource=server)
            return McpToolsDiscoverResult(
                tools=[],
                state=McpServerStateEnum.UNREACHABLE,
                state_message=str(e),
            )
        await _record_discovery(server, McpServerStateEnum.READY, None)
        audit.record("success", resource=server)
        return McpToolsDiscoverResult(
            tools=[_tool_info(tool) for tool in result.tools],
            state=McpServerStateEnum.READY,
            session_required=result.session_required,
            protocol_version=result.protocol_version,
        )


@router.post("/{id}/tools/call", response_model=McpToolCallResult)
async def call_mcp_server_tool(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: McpToolCallRequest,
    request: Request,
):
    """Invoke one tool on the upstream with the platform's stored credentials.

    Open to anyone who may already call the server through the gateway (the
    ``/my-mcp-servers`` predicate), since the test panel is the consumer's.
    Every call is audited with the tool name and outcome; the arguments are
    never written anywhere, not to the audit event and not to the log.
    """
    server = await _readable_server(session, ctx, id)
    with ManagementAudit(ctx, "mcp_server.call_tool", request, id) as audit:
        audit.bind_owner(server)
        started = time.monotonic()
        if server.builtin:
            result = await _builtin_call(request, ctx, input.name, input.arguments)
            is_error = bool(result.get("isError"))
            audit.record(
                "failed" if is_error else "success",
                resource=server,
                extra={"tool_name": input.name, "duration_ms": _elapsed_ms(started)},
            )
            return McpToolCallResult(
                result=result,
                is_error=is_error,
                duration_ms=_elapsed_ms(started),
            )
        try:
            result = await call_tool(
                server.endpoint_url,
                server.transport.value,
                server.upstream_path,
                _upstream_auth(server),
                input.name,
                input.arguments,
            )
        except McpClientError as e:
            audit.record(
                "failed",
                resource=server,
                extra={"tool_name": input.name, "duration_ms": _elapsed_ms(started)},
            )
            raise BadRequestException(message=str(e))
        is_error = bool(result.get("isError"))
        audit.record(
            "failed" if is_error else "success",
            resource=server,
            extra={"tool_name": input.name, "duration_ms": _elapsed_ms(started)},
        )
        return McpToolCallResult(
            result=result,
            is_error=is_error,
            duration_ms=_elapsed_ms(started),
        )


@router.get(
    "/{id}/tools",
    response_model=McpToolsPublic,
    response_model_exclude_none=True,
)
async def get_mcp_server_tools(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    params: McpToolListParams = Depends(),
):
    """The governed tool catalog of one server, from the database.

    Unlike ``tools/discover`` (a live upstream pull), this returns the stored
    rows with their governance state — enabled, policy override — so the detail
    page can manage them. The built-in assistant keeps its tools in code and
    has no rows here.
    """
    from gpustack.server.mcp_tool_service import tool_public

    server = await _readable_server(session, ctx, id)
    result = await McpTool.paginated_by_query(
        session=session,
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by,
        extra_conditions=[
            McpTool.deleted_at.is_(None),
            McpTool.mcp_server_id == id,
        ],
    )
    items = [tool_public(tool, server) for tool in result.items]
    return McpToolsPublic(pagination=result.pagination, items=items)


@router.post(
    "/{id}/tools/sync",
    response_model=McpToolSyncResult,
    dependencies=_write_gate,
)
async def sync_mcp_server_tools(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: McpToolSyncRequest,
    request: Request,
):
    """Reconcile the catalog with the upstream: dry-run previews, apply writes.

    New tools land disabled; vanished tools are marked disabled rather than
    deleted. Audited because an apply changes what the hub serves.
    """
    from gpustack.server.mcp_tool_service import sync_mcp_tools

    server = await _visible_server(session, ctx, id)
    assert_org_owned_writable(ctx, server, resource_label="MCP server")
    _assert_not_builtin(server)
    with ManagementAudit(ctx, "mcp_server.sync_tools", request, id) as audit:
        audit.bind_owner(server)
        result = await sync_mcp_tools(session, server, input.dry_run)
        audit.record(
            "success" if result.state == McpServerStateEnum.READY else "failed",
            resource=server,
            extra={
                "dry_run": input.dry_run,
                "added": len(result.added),
                "removed": len(result.removed),
                "schema_changed": len(result.schema_changed),
            },
        )
        return result


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _client_configs(base_url: str, server: McpServer, path: str) -> Dict[str, str]:
    """Ready-to-paste configs for Claude, Codex and Cursor.

    The key is a placeholder in all three: the server never hands back a
    credential, and the gateway adds the upstream one itself. Every variant is
    Streamable HTTP, the only transport a registered server can have.
    """
    url = f"{base_url}{path}"
    name = server.slug
    key = "YOUR_GPUSTACK_API_KEY"
    claude = {
        "mcpServers": {
            name: {
                "type": "http",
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
    path = (
        "/mcp"
        if server.builtin
        else f"/mcp/{owner_names.get(server.owner_principal_id, 'default')}/{server.slug}"
    )
    # Prefer the configured external URL: request.base_url reflects where the
    # API call came from, which behind a reverse proxy or dev port is not the
    # address clients should use.
    cfg = get_global_config()
    external_url = cfg.server_external_url if cfg else None
    base_url = (
        external_url.rstrip("/") if external_url else str(request.base_url).rstrip("/")
    )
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
    # The built-in assistant requires management scope at its endpoint, so the
    # consumption view offers it to platform admins only (above); hide it from
    # everyone else rather than list a server they cannot call.
    conditions.append(col(McpServer.builtin).is_(False))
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
