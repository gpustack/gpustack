"""Platform usage dashboard with a common, edition-independent contract."""

from typing import Annotated

from fastapi import APIRouter, Query, Request

from gpustack.api.tenant import resolve_tenant_context
from gpustack.schemas.dashboard_overview import DashboardOverview, DashboardQuery
from gpustack.server.dashboard_overview import get_overview
from gpustack.server.deps import CurrentUserDep, SessionDep

router = APIRouter()


@router.get('/overview', response_model=DashboardOverview)
async def overview(
    session: SessionDep,
    user: CurrentUserDep,
    request: Request,
    query: Annotated[DashboardQuery, Query()],
) -> DashboardOverview:
    ctx = await resolve_tenant_context(
        request,
        user,
        x_organization_id=request.headers.get('X-Organization-Id'),
    )
    return await get_overview(session, ctx, query.period, query.cluster_id)
