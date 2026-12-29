"""The governed MCP tool catalog: management list, governance edit, access.

Tools are scoped through their provider: a tool carries no Org of its own, so
visibility and write rights ride the parent server. The consumption catalog
(``/my-mcp-tools``) applies the layered rule — provider gate AND tool enabled
AND tool policy — while the management catalog shows an Org's tools regardless
of their enabled state.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Request
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.management_audit import ManagementAudit
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    assert_resource_visible,
    require_org_role,
)
from gpustack.schemas.common import DatabaseId
from gpustack.schemas.mcp_servers import (
    McpServer,
    McpTool,
    McpToolAccessList,
    McpToolAccessUpdate,
    McpToolListParams,
    McpToolMember,
    McpToolMembers,
    McpToolPublic,
    McpToolsPublic,
    McpToolUpdate,
)
from gpustack.schemas.principals import OrgRole
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.mcp_tool_service import (
    callable_tool_conditions,
    list_tool_principals,
    management_tool_conditions,
    queue_server_gateway_refresh,
    replace_tool_principals,
    tool_member,
    tool_public,
)

logger = logging.getLogger(__name__)

router = APIRouter()
my_mcp_tools_router = APIRouter()

_write_gate = [Depends(require_org_role(OrgRole.OWNER))]


async def _servers_map(
    session: AsyncSession, tools: List[McpTool]
) -> Dict[int, McpServer]:
    server_ids = {tool.mcp_server_id for tool in tools}
    if not server_ids:
        return {}
    rows = (
        await session.exec(select(McpServer).where(col(McpServer.id).in_(server_ids)))
    ).all()
    return {server.id: server for server in rows}


def _project_tools(
    tools: List[McpTool], servers: Dict[int, McpServer]
) -> List[McpToolPublic]:
    items: List[McpToolPublic] = []
    for tool in tools:
        server = servers.get(tool.mcp_server_id)
        if server is not None:
            items.append(tool_public(tool, server))
    return items


def _project_member_tools(
    tools: List[McpTool], servers: Dict[int, McpServer]
) -> List[McpToolMember]:
    items: List[McpToolMember] = []
    for tool in tools:
        server = servers.get(tool.mcp_server_id)
        if server is not None:
            items.append(tool_member(tool, server))
    return items


async def _tool_and_server(
    session: AsyncSession, ctx: TenantContext, tool_id: int
) -> tuple:
    """Load a tool and its provider, 404 when either is invisible to the caller."""
    tool = await McpTool.one_by_id(session, tool_id)
    if tool is None or tool.deleted_at is not None:
        raise NotFoundException(message=f"MCP tool {tool_id} not found")
    server = await McpServer.one_by_id(session, tool.mcp_server_id)
    if server is None or server.deleted_at is not None:
        raise NotFoundException(message=f"MCP tool {tool_id} not found")
    assert_resource_visible(
        ctx, server, not_found_message=f"MCP tool {tool_id} not found"
    )
    return tool, server


@router.get("", response_model=McpToolsPublic, response_model_exclude_none=True)
async def get_mcp_tools(
    session: SessionDep,
    ctx: TenantContextDep,
    params: McpToolListParams = Depends(),
    search: Optional[str] = None,
    mcp_server_id: Optional[DatabaseId] = None,
    enabled: Optional[bool] = None,
):
    """The management catalog: an Org's tools, enabled or not."""
    fields: Dict[str, Any] = {}
    if mcp_server_id is not None:
        fields["mcp_server_id"] = mcp_server_id
    if enabled is not None:
        fields["enabled"] = enabled
    fuzzy_fields: Dict[str, Any] = {"name": search} if search else {}
    conditions = await management_tool_conditions(session, ctx)
    result = await McpTool.paginated_by_query(
        session=session,
        fields=fields,
        fuzzy_fields=fuzzy_fields,
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by,
        extra_conditions=conditions,
    )
    servers = await _servers_map(session, result.items)
    items = _project_tools(result.items, servers)
    return McpToolsPublic(pagination=result.pagination, items=items)


@router.patch(
    "/{id}",
    response_model=McpToolPublic,
    response_model_exclude_none=True,
    dependencies=_write_gate,
)
async def update_mcp_tool(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: McpToolUpdate,
    request: Request = None,
):
    """Enable, alias or set a tool's policy override.

    ``access_policy`` is applied only when present in the request body; an
    explicit ``null`` clears the override back to inheriting the provider.
    """
    from gpustack.routes.mcp_servers import _assert_not_builtin

    with ManagementAudit(ctx, "mcp_tool.update", request, id) as audit:
        tool, server = await _tool_and_server(session, ctx, id)
        assert_org_owned_writable(ctx, server, resource_label="MCP tool")
        _assert_not_builtin(server)
        audit.bind_owner(server)
        data = input.model_dump(exclude_unset=True)
        if "access_policy" not in input.model_fields_set:
            data.pop("access_policy", None)
        try:
            await tool.update(session, source=data, auto_commit=False)
            queue_server_gateway_refresh(session, server)
            await session.commit()
            audit.record("committed", resource=tool)
            await session.refresh(tool)
            return tool_public(tool, server)
        except Exception:
            logger.exception("Failed to update MCP tool %s", id)
            await session.rollback()
            raise InternalServerErrorException(
                message=f"Failed to update MCP tool {id}"
            ) from None


@router.get(
    "/{id}/access",
    response_model=McpToolAccessList,
    dependencies=_write_gate,
)
async def get_mcp_tool_access(session: SessionDep, ctx: TenantContextDep, id: int):
    tool, server = await _tool_and_server(session, ctx, id)
    return McpToolAccessList(
        access_policy=tool.access_policy,
        inherited_access_policy=server.access_policy,
        principals=await list_tool_principals(session, id),
    )


@router.put(
    "/{id}/access",
    response_model=McpToolAccessList,
    dependencies=_write_gate,
)
async def update_mcp_tool_access(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    access_request: McpToolAccessUpdate,
    request: Request = None,
):
    from gpustack.routes.mcp_servers import _assert_not_builtin, _validate_principals

    with ManagementAudit(ctx, "mcp_tool.set_access", request, id) as audit:
        tool, server = await _tool_and_server(session, ctx, id)
        assert_org_owned_writable(ctx, server, resource_label="MCP tool")
        _assert_not_builtin(server)
        audit.bind_owner(server)
        if access_request.principals is not None:
            await _validate_principals(
                session, access_request.principals, server.owner_principal_id
            )
        try:
            source: Dict[str, Any] = {}
            if "access_policy" in access_request.model_fields_set:
                source["access_policy"] = access_request.access_policy
            await tool.update(session, source=source, auto_commit=False)
            if access_request.principals is not None:
                await replace_tool_principals(
                    session, id, [p.principal_id for p in access_request.principals]
                )
            queue_server_gateway_refresh(session, server)
            await session.commit()
            audit.record("committed", resource=tool)
        except Exception:
            logger.exception("Failed to set access on MCP tool %s", id)
            await session.rollback()
            raise InternalServerErrorException(
                message="Failed to set MCP tool access"
            ) from None
        return McpToolAccessList(
            access_policy=tool.access_policy,
            inherited_access_policy=server.access_policy,
            principals=await list_tool_principals(session, id),
        )


@my_mcp_tools_router.get(
    "", response_model=McpToolMembers, response_model_exclude_none=True
)
async def get_my_mcp_tools(
    session: SessionDep,
    ctx: TenantContextDep,
    params: McpToolListParams = Depends(),
    search: Optional[str] = None,
    mcp_server_id: Optional[DatabaseId] = None,
):
    """The consumption catalog: tools the caller may actually call."""
    fields: Dict[str, Any] = {}
    if mcp_server_id is not None:
        fields["mcp_server_id"] = mcp_server_id
    fuzzy_fields: Dict[str, Any] = {"name": search} if search else {}
    conditions = await callable_tool_conditions(session, ctx)
    result = await McpTool.paginated_by_query(
        session=session,
        fields=fields,
        fuzzy_fields=fuzzy_fields,
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by,
        extra_conditions=conditions,
    )
    servers = await _servers_map(session, result.items)
    items = _project_member_tools(result.items, servers)
    return McpToolMembers(pagination=result.pagination, items=items)
