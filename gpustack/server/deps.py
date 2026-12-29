from typing import Annotated, Optional
from fastapi import Depends, Query
from sqlmodel.ext.asyncio.session import AsyncSession
from gpustack.schemas.users import User
from gpustack.api.auth import get_admin_user, get_current_user
from gpustack.api.tenant import (
    TenantContext,
    get_tenant_context,
    require_platform_admin,
)
from gpustack.server.db import get_session
from gpustack.schemas.common import ListParams


async def get_list_params(
    page: int = Query(default=1),
    perPage: int = Query(default=100),
    watch: bool = Query(default=False),
    sort_by: Optional[str] = Query(
        default=None,
        description="Sorting in the format: field1,-field2,field3. A leading '-' indicates descending order.",
    ),
) -> ListParams:
    return ListParams.model_construct(
        page=page, perPage=perPage, watch=watch, sort_by=sort_by
    )


SessionDep = Annotated[AsyncSession, Depends(get_session)]
ListParamsDep = Annotated[ListParams, Depends(get_list_params)]
CurrentUserDep = Annotated[User, Depends(get_current_user)]
CurrentAdminUserDep = Annotated[User, Depends(get_admin_user)]
TenantContextDep = Annotated[TenantContext, Depends(get_tenant_context)]
PlatformAdminDep = Annotated[TenantContext, Depends(require_platform_admin)]
