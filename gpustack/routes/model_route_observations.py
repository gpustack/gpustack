"""Operational route data is limited to the route owner's management scope."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from typing import (
    Annotated,
    AsyncIterator,
    Dict,
    List,
    Optional,
    Tuple,
)

from fastapi import APIRouter, Depends, Query
from sqlalchemy.exc import InterfaceError, OperationalError, TimeoutError
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    ForbiddenException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.api.tenant import (
    TenantContext,
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.mixins.active_record import fuzzy_like
from gpustack.routes.model_routes import (
    _strip_plugin_meta_keys,
    route_target_conditions,
)
from gpustack.schemas import model_route_observations as obs
from gpustack.schemas.model_routes import ModelRoute, ModelRoutePublic
from gpustack.schemas.principals import PrincipalType
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.route_observations import control, usage


async def _management_context(ctx: TenantContextDep) -> AsyncIterator[None]:
    # The shared Org role gate also admits a legacy system token. Usage
    # summaries are reserved for interactive management users.
    if ctx.user is None or ctx.user.kind == PrincipalType.SYSTEM:
        raise ForbiddenException("User credentials required")
    try:
        yield
    except (OperationalError, InterfaceError, TimeoutError) as exc:
        raise ServiceUnavailableException("Route observations unavailable") from exc


router = APIRouter(dependencies=[Depends(_management_context)])
_Owners = Dict[int, Optional[int]]
_Ranked = Tuple[obs.AttentionKind, obs.RouteSummary]


def _visible(ctx: TenantContext) -> List:
    return [
        ModelRoute.deleted_at.is_(None),
        *tenant_list_conditions(ctx, ModelRoute),
    ]


async def _managed_route(
    session: AsyncSession, ctx: TenantContext, route_id: int
) -> ModelRoute:
    statement = select(ModelRoute).where(ModelRoute.id == route_id, *_visible(ctx))
    route = (await session.exec(statement)).first()
    assert_resource_visible(ctx, route, not_found_message="Route not found")
    if route.deleted_at or (
        route.owner_principal_id is None and ctx.current_principal_id is not None
    ):
        raise NotFoundException("Route not found")
    return route


async def _summaries(
    session: AsyncSession,
    ctx: TenantContext,
    owners: _Owners,
    *,
    include_usage: bool = False,
) -> List[obs.RouteSummary]:
    if not owners:
        return []
    groups = await control.target_groups(
        session, owners, ctx=ctx, include_usage=include_usage
    )
    evidence = await usage.summaries(session, groups) if include_usage else {}
    return [
        obs.RouteSummary(
            route_id=route_id,
            control=control.management_control(groups[route_id]),
            usage=evidence.get(route_id),
        )
        for route_id in owners
    ]


@router.get("")
async def get_route_observations(
    session: SessionDep,
    ctx: TenantContextDep,
    route_id: Annotated[List[obs.RouteId], Query(min_length=1, max_length=100)],
    include_usage: bool = True,
) -> obs.RouteObservationBatch:
    ids = list(dict.fromkeys(route_id))
    statement = select(ModelRoute.id, ModelRoute.owner_principal_id).where(
        *_visible(ctx), col(ModelRoute.id).in_(ids)
    )
    owners = dict((await session.exec(statement)).all())
    items = await _summaries(
        session,
        ctx,
        {i: owners[i] for i in ids if i in owners},
        include_usage=include_usage,
    )
    return obs.RouteObservationBatch(as_of=datetime.now(timezone.utc), items=items)


async def _attention_owners(
    session: AsyncSession, ctx: TenantContext, params: obs.AttentionQuery
) -> _Owners:
    conditions = _visible(ctx)
    conditions.extend(route_target_conditions(params.model_id, params.provider_id))
    if params.route_id is not None:
        conditions.append(ModelRoute.id == params.route_id)
    if params.name:
        conditions.append(ModelRoute.name == params.name)
    if params.search:
        conditions.append(fuzzy_like(ModelRoute.name, params.search))
    statement = select(ModelRoute.id, ModelRoute.owner_principal_id).where(*conditions)
    return dict((await session.exec(statement)).all())


async def _ranked(
    session: AsyncSession, ctx: TenantContext, owners: _Owners
) -> List[_Ranked]:
    # The overview counts all visible routes, independent of list pagination.
    # Bound every IN predicate, and hydrate full parent records for one page only.
    ids = list(owners)
    results = []
    for start in range(0, len(ids), 500):
        batch = {i: owners[i] for i in ids[start : start + 500]}
        for summary in await _summaries(session, ctx, batch):
            kind = control.attention_kind(summary)
            if kind:
                results.append((kind, summary))
    return sorted(results, key=lambda item: item[1].route_id)


def _attention_slice(
    ctx: TenantContext,
    params: obs.AttentionQuery,
    ranked: List[_Ranked],
    owners: _Owners,
) -> Tuple[List[_Ranked], Optional[str]]:
    size = params.perPage or params.limit
    rows = [r for r in ranked if params.kind in ("all", r[0])]
    # The cursor detects a changed order or scope. Every request independently
    # re-authorizes rows, so a cursor is never a grant to read another page.
    snapshot = [
        ctx.user.id,
        ctx.current_principal_id,
        params.model_dump(exclude={"cursor", "page"}),
        [(k, s.route_id, owners[s.route_id]) for k, s in ranked],
    ]
    key = hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()
    offset = (params.page - 1) * size
    if params.cursor is not None:
        signature, _, position = params.cursor.partition(".")
        if signature != key or not position.isdecimal():
            raise ConflictException(
                "Route observations changed. Reload the first page."
            )
        offset = int(position)
    end = offset + size
    return rows[offset:end], f"{key}.{end}" if end < len(rows) else None


@router.get("/attention")
async def get_route_attention(
    session: SessionDep,
    ctx: TenantContextDep,
    params: Annotated[obs.AttentionQuery, Query()],
) -> obs.AttentionPage:
    owners = await _attention_owners(session, ctx, params)
    ranked = await _ranked(session, ctx, owners)
    counts = Counter(kind for kind, _ in ranked)
    page, cursor = _attention_slice(ctx, params, ranked, owners)
    items = []
    if page:
        ids = [summary.route_id for _, summary in page]
        statement = select(ModelRoute).where(
            *_visible(ctx), col(ModelRoute.id).in_(ids)
        )
        routes = (await session.exec(statement)).all()
        _strip_plugin_meta_keys(routes)
        by_id = {route.id: route for route in routes}
        for kind, summary in page:
            route = by_id.get(summary.route_id)
            if route is None or route.owner_principal_id != owners[summary.route_id]:
                raise ConflictException(
                    "Route ownership changed. Reload the first page."
                )
            public = ModelRoutePublic.model_validate(route, from_attributes=True)
            # The deployment that originally created an automatic route can
            # be gone. Only link IDs that passed current target visibility.
            pools = (summary.control.primary, summary.control.backup)
            if public.created_model_id not in {
                d.model_id for pool in pools for d in pool.deployments or ()
            }:
                public.created_model_id = None
            items.append(
                obs.AttentionItem(
                    route=public,
                    summary=summary,
                    kind=kind,
                )
            )
    return obs.AttentionPage(
        as_of=datetime.now(timezone.utc),
        counts=obs.AttentionCounts(total=len(ranked), **counts),
        items=items,
        next_cursor=cursor,
    )


@router.get("/{route_id}")
async def get_route_observation_detail(
    session: SessionDep,
    ctx: TenantContextDep,
    route_id: obs.RouteId,
    window_minutes: obs.WindowMinutes = obs.DEFAULT_WINDOW_MINUTES,
    retry_timeout: bool = False,
) -> obs.RouteObservationDetail:
    route = await _managed_route(session, ctx, route_id)
    owners = {route_id: route.owner_principal_id}
    groups = await control.target_groups(
        session, owners, ctx=ctx, include_names=True, include_usage=True
    )
    rows = groups[route_id]
    detail = await usage.detail(
        session, rows, window_minutes=window_minutes, retry_timeout=retry_timeout
    )
    return obs.RouteObservationDetail(
        route_id=route_id,
        as_of=datetime.now(timezone.utc),
        control=control.management_control(rows),
        **detail.model_dump(),
    )
