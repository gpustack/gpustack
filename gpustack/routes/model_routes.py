import logging
import secrets
from sqlalchemy import true
from sqlalchemy.orm import selectinload
from sqlmodel import and_, col, func, or_, select
from sqlmodel.ext.asyncio.session import AsyncSession
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from gpustack.schemas.common import DatabaseId
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteCreate,
    ModelRouteUpdate,
    ModelRoutePublic,
    ModelRoutesPublic,
    ModelRouteListParams,
    ModelRouteTarget,
    ModelRouteTargetUpdate,
    ModelRouteTargetUpdateItem,
    ModelRouteTargetUpdateWithPlugins,
    ModelRouteTargetPublic,
    ModelRouteTargetsPublic,
    ModelRouteTargetListParams,
    SetFallbackTargetInput,
    ModelAuthorizationList,
    ModelAuthorizationUpdate,
    ModelPrincipalAccess,
    ModelPrincipalRef,
    ModelUserAccessExtended,
    MyModel,
    TargetStateEnum,
    effective_route_name,
)
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.principals import platform_principal_id
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.models import DECISION_IMAGE_INPUT_ASSETS, Model
from gpustack.server.bus import Event
from gpustack.server.controllers import notify_model_ai_proxy_change
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.route_observations.assignment import (
    ASSIGNMENT_KEY,
    Assignments,
    assignments,
    mark_assignment_change,
)
from gpustack.api.streaming import tenant_streaming
from gpustack.api.tenant import (
    TenantContext,
    assert_resource_visible,
    bypass_tenant_filter,
    tenant_list_conditions,
    tenant_stream_filter,
)
from gpustack.schemas.users import User
from gpustack.api.management_audit import ManagementAudit
from gpustack.api.exceptions import (
    AlreadyExistsException,
    InternalServerErrorException,
    NotFoundException,
    InvalidException,
)
from gpustack.server.services import (
    ModelRouteService,
    revoke_model_access_cache,
)
from gpustack.routes.model_common import (
    ModelStateFilterEnum,
    build_category_conditions,
    categories_filter,
    state_stream_filter,
)
from gpustack.routes.plugins import (
    dispatch_route_hooks,
    dispatch_target_hooks,
    enrich_routes,
    enrich_targets,
)
from gpustack.routes.plugins.lb.plugin import LB_MODE_META_KEY

logger = logging.getLogger(__name__)

router = APIRouter()
target_router = APIRouter()
my_models_router = APIRouter()


@router.get("", response_model=ModelRoutesPublic, response_model_exclude_none=True)
async def get_model_routes(
    ctx: TenantContextDep,
    params: ModelRouteListParams = Depends(),
    name: str = None,
    search: str = None,
    categories: Optional[List[str]] = Query(None, description="Filter by categories."),
    route_id: Optional[DatabaseId] = None,
    model_id: Optional[DatabaseId] = None,
    provider_id: Optional[DatabaseId] = None,
):
    target_filters = route_target_conditions(model_id, provider_id)
    if params.watch and target_filters:
        # Route watch records do not contain target membership. A stale
        # membership snapshot would omit new links and retain removed ones.
        raise InvalidException("Target filters require a paginated route query")
    return await _get_model_routes(
        ctx=ctx,
        params=params,
        name=name,
        search=search,
        categories=categories,
        route_id=route_id,
        target_filters=target_filters,
    )


def route_target_conditions(
    model_id: Optional[int], provider_id: Optional[int]
) -> List:
    """Filter parent routes before pagination, even with repeated targets."""
    target = ModelRouteTarget
    return [
        select(target.id)
        .where(
            target.route_id == ModelRoute.id,
            target.deleted_at.is_(None),
            column == value,
        )
        .exists()
        for column, value in (
            (target.model_id, model_id),
            (target.provider_id, provider_id),
        )
        if value is not None
    ]


def _model_route_grant_conditions(ctx: TenantContext) -> list:
    """OR-set making a ``ModelRoute`` list query mirror what a member of
    the current Org would see — owner-equality PLUS PUBLIC/AUTHED PLUS
    any grant from ``model_route_principals`` that names the current
    principal. Used in place of ``tenant_list_conditions`` on the
    consumption path (admin act-as ``my-models``); the management
    endpoint (``GET /model-routes``) keeps the narrower owner filter so
    it stays a "manage what you own" view.
    """
    if ctx.current_principal_id is None:
        return []
    grant_exists = (
        select(ModelRoutePrincipalLink.id)
        .where(
            ModelRoutePrincipalLink.route_id == ModelRoute.id,
            ModelRoutePrincipalLink.principal_id == ctx.current_principal_id,
            ModelRoutePrincipalLink.deleted_at.is_(None),
        )
        .exists()
    )
    return [
        or_(
            col(ModelRoute.access_policy).in_(
                (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED)
            ),
            ModelRoute.owner_principal_id == ctx.current_principal_id,
            grant_exists,
        )
    ]


async def _model_route_visible_to_ctx(
    session: AsyncSession,
    ctx: TenantContext,
    route: ModelRoute,
) -> bool:
    """Single-row mirror of :func:`_model_route_grant_conditions`."""
    if ctx.current_principal_id is None:
        return True
    if route.access_policy in (AccessPolicyEnum.PUBLIC, AccessPolicyEnum.AUTHED):
        return True
    if route.owner_principal_id == ctx.current_principal_id:
        return True
    stmt = (
        select(ModelRoutePrincipalLink.id)
        .where(
            ModelRoutePrincipalLink.route_id == route.id,
            ModelRoutePrincipalLink.principal_id == ctx.current_principal_id,
            ModelRoutePrincipalLink.deleted_at.is_(None),
        )
        .limit(1)
    )
    return (await session.exec(stmt)).first() is not None


def _my_model_visibility_sql(ctx: TenantContext):
    """SQL predicate partitioning ``MyModel`` rows by the caller's context.

    The view emits one row per (user, route, granting-principal) chain.
    Personal scope shows only USER/GROUP-mediated grants plus PUBLIC /
    AUTHED; Org act-as shows only grants tied to that specific Org plus
    PUBLIC / AUTHED. Returns ``None`` when no filtering applies
    (platform admin in All mode shouldn't reach the MyModel path; for
    safety we treat a missing context as no-op).
    """
    if ctx.current_principal_id is None:
        return None
    if ctx.current_is_personal_scope:
        return or_(
            MyModel.via_principal_id.is_(None),
            MyModel.via_principal_kind.in_(("USER", "GROUP")),
        )
    return or_(
        MyModel.via_principal_id.is_(None),
        MyModel.via_principal_id == ctx.current_principal_id,
    )


def _my_model_visibility_predicate(
    ctx: TenantContext,
) -> Optional[Callable[[Any], bool]]:
    """Python mirror of :func:`_my_model_visibility_sql` for the
    streaming path, which can't push WHERE clauses past the event bus.
    """
    if ctx.current_principal_id is None:
        return None
    if ctx.current_is_personal_scope:

        def _ok(data: Any) -> bool:
            return getattr(data, "via_principal_id", None) is None or getattr(
                data, "via_principal_kind", None
            ) in ("USER", "GROUP")

        return _ok
    org_id = ctx.current_principal_id

    def _ok(data: Any) -> bool:
        return (
            getattr(data, "via_principal_id", None) is None
            or getattr(data, "via_principal_id", None) == org_id
        )

    return _ok


async def _fetch_granted_route_ids(ctx: TenantContext) -> Set[int]:
    """Snapshot the set of route IDs granted to ``current_principal_id``
    via ``model_route_principals``. Used by the streaming path to keep
    the SSE filter sync; the snapshot can drift if grants change while
    a stream is open, but ``ModelRoute`` events don't fire on grant
    edits either, so clients reconnect to refresh.
    """
    async with async_session() as session:
        return set(
            (
                await session.exec(
                    select(ModelRoutePrincipalLink.route_id).where(
                        ModelRoutePrincipalLink.principal_id
                        == ctx.current_principal_id,
                        ModelRoutePrincipalLink.deleted_at.is_(None),
                    )
                )
            ).all()
        )


async def _build_route_grant_stream_filter(
    ctx: Optional[TenantContext],
    target_class,
    include_grants: bool,
) -> Optional[Callable[[Any], bool]]:
    """Streaming counterpart to :func:`_model_route_grant_conditions`.
    Returns ``None`` when no grant filtering applies (non-grants path,
    non-ModelRoute target, or admin "All" mode without a principal).
    """
    if (
        ctx is None
        or target_class is not ModelRoute
        or not include_grants
        or ctx.current_principal_id is None
    ):
        return None
    granted_route_ids = await _fetch_granted_route_ids(ctx)
    return _model_route_grant_predicate(ctx, granted_route_ids)


def _model_route_grant_predicate(
    ctx: TenantContext, granted_route_ids: Set[int]
) -> Callable[[Any], bool]:
    """Python mirror of :func:`_model_route_grant_conditions` for the
    streaming path. ``granted_route_ids`` is snapshotted at stream start
    — ``ModelRoute`` events don't fire on ``model_route_principals``
    changes, so a mid-stream grant edit isn't observable here either
    way; clients reconnect to refresh.
    """
    current_principal_id = ctx.current_principal_id

    def _ok(data: Any) -> bool:
        if getattr(data, "access_policy", None) in (
            AccessPolicyEnum.PUBLIC,
            AccessPolicyEnum.AUTHED,
        ):
            return True
        if getattr(data, "owner_principal_id", None) == current_principal_id:
            return True
        return getattr(data, "id", None) in granted_route_ids

    return _ok


def _route_consumption_stream_filter(
    *predicates: Optional[Callable[[Any], bool]],
) -> Callable[[Any], bool]:
    """Combine grant and per-user policies for the consumption views."""
    active = [predicate for predicate in predicates if predicate is not None]
    return lambda data: all(predicate(data) for predicate in active)


def _state_conditions(
    target_class: Union[ModelRoute, MyModel],
    state: Optional[ModelStateFilterEnum],
) -> list:
    """Route readiness mirrors Model state: a route is READY when at least
    one target is ready, NOT_READY when it has targets but none ready, and
    STOPPED when it has no targets at all."""
    if state == ModelStateFilterEnum.READY:
        return [col(target_class.ready_targets) > 0]
    if state == ModelStateFilterEnum.NOT_READY:
        return [
            and_(
                col(target_class.ready_targets) == 0,
                col(target_class.targets) > 0,
            )
        ]
    if state == ModelStateFilterEnum.STOPPED:
        return [col(target_class.targets) == 0]
    return []


def _public_assignment_meta(value: Any) -> Any:
    # Local change records wrap each side in a sequence, remote ones
    # contain the old and new dictionaries directly. Neither is mutable here.
    if isinstance(value, (list, tuple)):
        return [_public_assignment_meta(side) for side in value]
    if isinstance(value, dict) and ASSIGNMENT_KEY in value:
        return {key: item for key, item in value.items() if key != ASSIGNMENT_KEY}
    return value


async def _project_route_watch(event: Event) -> None:
    """Keep internal attribution timestamps off catalog and management streams."""
    if isinstance(event.data, ModelRoutePublic):
        event.data.meta = _public_assignment_meta(event.data.meta)
    if event.changed_fields and "meta" in event.changed_fields:
        event.changed_fields["meta"] = _public_assignment_meta(
            event.changed_fields["meta"]
        )


# The public projection is independent of the caller and the active tenant.
_project_route_watch._cacheable = True


async def _get_model_routes(
    params: ModelRouteListParams,
    name: str = None,
    search: str = None,
    categories: Optional[List[str]] = None,
    state: Optional[ModelStateFilterEnum] = None,
    user_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
    target_class: Union[ModelRoute, MyModel] = ModelRoute,
    ctx: Optional[TenantContext] = None,
    include_grants: bool = False,
    include_owner_prefix: bool = False,
    route_id: Optional[int] = None,
    target_filters: Optional[List] = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    filters = {
        "name": name or None,
        "id": route_id,
        "user_id": user_id,
        "owner_principal_id": owner_principal_id,
    }
    fields = {key: value for key, value in filters.items() if value is not None}
    fields["deleted_at"] = None

    # Apply tenant scoping to the streaming path too. Skipped for the MyModel
    # view which handles visibility through its own SQL view definition,
    # and for the grants-inclusive consumption path which needs an OR
    # against ``model_route_principals`` that a single field-equality
    # can't express.
    if (
        ctx is not None
        and target_class is ModelRoute
        and not include_grants
        and ctx.current_principal_id is not None
        and "owner_principal_id" not in fields
    ):
        fields["owner_principal_id"] = ctx.current_principal_id

    my_model_sql_filter = None
    my_model_stream_filter: Optional[Callable[[Any], bool]] = None
    if target_class is MyModel and ctx is not None:
        my_model_sql_filter = _my_model_visibility_sql(ctx)
        my_model_stream_filter = _my_model_visibility_predicate(ctx)

    if params.watch:
        # Snapshot grant-mediated route ids only on the streaming path —
        # the paginated branch below pushes the same predicate into SQL
        # via ``_model_route_grant_conditions`` and doesn't need the
        # extra round-trip.
        route_grant_stream_filter = await _build_route_grant_stream_filter(
            ctx, target_class, include_grants
        )

        stream_predicates = [
            p
            for p in (
                (
                    (
                        lambda d: state_stream_filter(
                            d, state, "ready_targets", "targets"
                        )
                    )
                    if state is not None
                    else None
                ),
                (lambda d: categories_filter(d, categories)) if categories else None,
            )
            if p is not None
        ]

        def _stream_filter(data: Any) -> bool:
            for p in stream_predicates:
                if not p(data):
                    return False
            return True

        # Consumption views include grants and public routes; management
        # streams use the entry point's owner-scoped default.
        visibility_filter = (
            _route_consumption_stream_filter(
                my_model_stream_filter, route_grant_stream_filter
            )
            if target_class is MyModel or include_grants
            else None
        )

        return StreamingResponse(
            tenant_streaming(
                target_class,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                filter_func=_stream_filter,
                visibility_filter=visibility_filter,
                event_transform=_project_route_watch,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        extra_conditions: list = list(target_filters or ())
        # Apply tenant scoping when caller passed a TenantContext. Per-user
        # visibility for ModelRoute is via the model_route_principals table.
        if ctx is not None and target_class is ModelRoute:
            if include_grants:
                extra_conditions.extend(_model_route_grant_conditions(ctx))
            else:
                extra_conditions.extend(tenant_list_conditions(ctx, ModelRoute))
        my_model_sql_filter = _append_my_model_conditions(
            extra_conditions, target_class, my_model_sql_filter
        )
        if my_model_sql_filter is not None:
            extra_conditions.append(my_model_sql_filter)
        if categories:
            conditions = build_category_conditions(session, target_class, categories)
            extra_conditions.append(or_(*conditions))

        extra_conditions.extend(_state_conditions(target_class, state))

        result = await target_class.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            page=params.page,
            per_page=params.perPage,
            order_by=params.order_by,
            extra_conditions=extra_conditions,
        )
        await _apply_effective_name_to_my_models(
            session, result.items, enabled=include_owner_prefix
        )
        # Only the hoisted lb mode on the list — the badge every row
        # wants. The full plugin sections stay detail-only, and meta is
        # dropped: a browse view shows neither plugin storage nor the
        # row's grab-bag column.
        _strip_plugin_meta_keys(result.items)
        return result


async def _apply_effective_name_to_my_models(
    session: AsyncSession,
    items: List[Union[ModelRoute, MyModel]],
    enabled: bool,
) -> None:
    """Overwrite ``item.name`` with the OpenAI-style effective name —
    bare for the platform Org, ``<owner-name>/<name>`` otherwise — so
    the My Models consumption surface (card, Open-in-Playground) uses
    the same id ``/v1/models`` reports. Cross-Org grants surface under
    their owning Org's prefix instead of the caller's current Org,
    which is the gap a frontend cache lookup can't close (the granting
    Org isn't in the caller's member list).

    Search/filter remain against the raw ``name`` column on the DB
    side. Writes go through ``__dict__`` rather than the attribute
    setter so SQLAlchemy's instrumentation doesn't mark the instance
    dirty — otherwise a later autoflush (or any caller that adds a
    commit downstream) would attempt to ``UPDATE`` the
    ``non_admin_user_models`` view and error. Pydantic's
    ``from_attributes`` reads via ``getattr``, which still resolves
    through ``__dict__``, so the response picks up the rewritten value.

    Gated per-endpoint via ``include_owner_prefix``, NOT per
    ``target_class``: ``get_my_models`` serves both the non-admin
    ``MyModel`` view and the admin ``ModelRoute`` table from one route,
    so keying the rewrite off the class diverged the two responses
    (admin saw raw names, non-admin saw prefixed) and broke frontend
    consumers that expect one ``name`` format. The endpoint now passes
    ``include_owner_prefix=True`` for both, while other listing
    surfaces leave it off and keep the raw ``name``. The ``enabled``
    short-circuit lives here rather than at the call site so
    ``_get_model_routes`` stays flat (its cyclomatic complexity is
    already at the limit).
    """
    if not enabled:
        return
    if not items:
        return
    owner_ids = {
        item.owner_principal_id for item in items if item.owner_principal_id is not None
    }
    if not owner_ids:
        return
    stmt = select(Principal.id, Principal.name).where(
        col(Principal.id).in_(owner_ids),
        Principal.kind == PrincipalType.ORG,
    )
    owner_names: Dict[int, Optional[str]] = dict((await session.exec(stmt)).all())
    platform_id = platform_principal_id()
    for item in items:
        owner_id = item.owner_principal_id
        item.__dict__['name'] = effective_route_name(
            route_name=item.name,
            owner_name=owner_names.get(owner_id) if owner_id is not None else None,
            is_platform_org=owner_id == platform_id,
        )


def _merge_meta_update(
    existing_meta: Optional[Dict[str, Any]], input_meta: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """The meta an explicit update writes: the client's keys minus the
    plugin-owned ones (registered names and derived keys alike), with
    the plugin-owned keys carried over from the stored row. Responses
    hide plugin-owned meta keys (see _strip_plugin_meta_keys), so a
    client round-tripping a response or editing unrelated metadata
    sends a meta without them — and a client that forges them anyway is
    dropped, because deleting or writing a policy is expressed through
    the plugins section, never through meta."""
    from gpustack.routes.plugins import route_plugin_meta_keys

    reserved = route_plugin_meta_keys()
    cleaned = {k: v for k, v in (input_meta or {}).items() if k not in reserved}
    preserved = {k: v for k, v in (existing_meta or {}).items() if k in reserved}
    return {**cleaned, **preserved}


def _route_section_error(route_name: Optional[str], reason: Any) -> InvalidException:
    """The error for a route write whose plugins section fails validation.

    Args:
        route_name: Name of the written route.
        reason: Why the section is rejected.

    Returns:
        The exception to raise.
    """
    return InvalidException(
        f"Invalid plugins section for ModelRoute '{route_name}': {reason}"
    )


async def _dispatch_route_hooks_or_400(
    session: AsyncSession, action: str, route: ModelRoute, sections: Any
) -> None:
    """Dispatch the route-plugin hooks; a ValueError raised on the way
    (pydantic ValidationError subclasses it, and _section_for's shape
    check raises it) means the plugins section is client input — answer
    400 rather than letting it surface as a 500 from the handler's
    generic wrapper."""
    try:
        await dispatch_route_hooks(action, route, sections, session)
    except ValueError as e:
        # Read the name before the rollback: it expires the instance, and
        # the refresh a later attribute read would trigger cannot run its
        # IO from this sync context.
        route_name = route.name
        await session.rollback()
        raise _route_section_error(route_name, e)


async def _dispatch_target_hooks_or_400(
    session: AsyncSession, action: str, target: ModelRouteTarget, sections: Any
) -> None:
    """The target-level twin of _dispatch_route_hooks_or_400: a plugin
    section that fails validation answers 400 instead of surfacing as a
    500 from the handler's generic wrapper (or, on the add-targets path
    where the batch runs before the handler's try, as an unhandled
    exception)."""
    try:
        await dispatch_target_hooks(action, target, sections, session)
    except ValueError as e:
        target_name = target.name
        await session.rollback()
        raise InvalidException(
            f"Invalid plugins section for target '{target_name}': {e}"
        )


async def _notify_ai_proxy_models(session: AsyncSession, model_ids: set) -> None:
    """Enqueue the ai-proxy reconcile for models whose routes changed.

    Always called AFTER the surrounding write committed, so a failure
    here must degrade to the next Model event rather than surface as a
    500 — the client would retry a write that actually succeeded (a
    retried create then hits AlreadyExists)."""
    if not model_ids:
        return
    try:
        await notify_model_ai_proxy_change(session, model_ids)
    except Exception:
        logger.exception(
            "Failed to enqueue the ai-proxy reconcile for models %s; "
            "the write is committed and the next Model event reconciles",
            sorted(model_ids),
        )


async def _assert_single_decision_image_contract(
    session: AsyncSession,
    sibling_targets: Optional[List[ModelRouteTarget]] = None,
    decision_provider_present: bool = False,
    declared_by_models: Optional[set] = None,
) -> None:
    """Refuse a route whose live targets spell decision images two ways.

    A gpustack-lb-typesafe provider target serves the hosted TypeSafe
    spelling (images through ``assets`` only) while a vLLM decision
    deployment accepts ``images`` only: one request cannot satisfy both, so
    load balancing across them fails whichever side is picked, and the
    route could publish only one of the spellings. The route is refused up
    front instead of publishing a contract that misleads one side.

    Args:
        session: Database session.
        sibling_targets: The route's other live targets, for the
            single-target write paths that validate one item at a time.
        decision_provider_present: Set by the caller when ``targets`` already
            holds a typesafe provider target (``validate_targets`` has the
            provider rows in hand and reports it rather than re-reading).
        declared_by_models: The ``decision_image_input`` values the caller
            already read off the model rows of ``targets``.
    """
    from gpustack.routes.plugins.decision_service.providers import (
        is_decision_config,
        model_decision_image_input,
    )

    declared = set(declared_by_models or ())
    sibling_model_ids = set()
    sibling_provider_ids = set()
    for sibling in sibling_targets or []:
        if sibling.deleted_at is not None:
            continue
        if sibling.model_id is not None:
            sibling_model_ids.add(sibling.model_id)
        if sibling.provider_id is not None:
            sibling_provider_ids.add(sibling.provider_id)
    if not decision_provider_present and not sibling_provider_ids:
        return
    if sibling_model_ids:
        models = await Model.all_by_fields(
            session=session,
            fields={},
            extra_conditions=[Model.id.in_(sibling_model_ids)],
        )
        declared.update(
            model_decision_image_input(model)
            for model in models
            if model.deleted_at is None
        )
    declared.discard(None)
    declared.discard(DECISION_IMAGE_INPUT_ASSETS)
    if not declared:
        return
    if not decision_provider_present:
        providers = await ModelProvider.all_by_fields(
            session=session,
            fields={},
            extra_conditions=[ModelProvider.id.in_(sibling_provider_ids)],
        )
        if not any(
            provider.deleted_at is None and is_decision_config(provider.config)
            for provider in providers
        ):
            return
    raise InvalidException(
        "A route cannot mix a gpustack-lb-typesafe provider target (images "
        "via 'assets') with a decision deployment that accepts images via "
        + ", ".join(sorted(declared))
        + "; split them into separate routes."
    )


async def _refresh_route_lb_mode(session: AsyncSession, route_id: int) -> None:
    """Synchronously re-derive ``meta["lb_mode"]``, the decision image
    contract (``meta["decision_image_input"]``), and the deployment-derived
    context length (``meta["max_model_len"]``) after a write commits. The API
    write path is the primary refresh point — the response of the save and the
    watch events it emits should carry the derived metadata the edit produced,
    not the previous one. The reconcile-side refresh covers the writes that
    have no API path (target state transitions and model metadata updates);
    both writers derive the same value and skip the write when nothing moved,
    so neither can fight the other. A failure here degrades to the async path
    rather than failing the committed save."""
    from gpustack.routes.plugins.lb.plugin import lb_plugin

    from gpustack.routes.plugins.decision_service.providers import (
        refresh_decision_image_input,
    )
    from gpustack.server.route_context_length import refresh_route_context_length

    try:
        route = await ModelRoute.one_by_id(session=session, id=route_id)
        if route is not None:
            await lb_plugin.refresh_lb_mode(route, session)
            # The same post-write refresh point carries the decision-image
            # contract: the route row a save's response (and the watch event
            # it emits) publishes must already declare how decision requests
            # with images are spelled, or Playground clients compose them
            # against the wrong contract.
            await refresh_decision_image_input(session, route.id)
            await refresh_route_context_length(session, route.id)
    except Exception:
        # A DB error mid-refresh leaves the session in a failed state;
        # without the rollback every subsequent use of the same session
        # by the caller (the fresh read, target refreshes) would raise
        # PendingRollbackError and turn the already-committed write
        # into a 500.
        try:
            await session.rollback()
        except Exception:
            logger.exception(
                "Rollback failed while recovering the route meta refresh for "
                "route %s",
                route_id,
            )
        logger.exception(
            "Failed to refresh route meta (lb_mode / decision_image_input / "
            "max_model_len) for route %s after write; the reconcile will retry",
            route_id,
        )


async def _route_with_fresh_lb_mode(session: AsyncSession, route_id: int) -> ModelRoute:
    """Re-read the route for a write response with ``meta["lb_mode"]``
    already refreshed and the same plugin strip/enrich the read path
    applies, so a client round-tripping the response cannot echo the
    derived storage keys back into the store."""
    await _refresh_route_lb_mode(session, route_id)
    route = await ModelRoute.one_by_id(session=session, id=route_id)
    if route is not None:
        await _apply_route_plugin_sections(session, [route])
        _strip_plugin_meta_keys([route])
    return route


def _strip_plugin_meta_keys(items: List[Any]) -> None:
    """Hide plugin-owned meta keys from responses: ``plugins.*`` is the
    plugins' public face, and a visible storage copy invites clients to
    write it directly. Derived keys are plugin-owned too, so they are
    hidden the same way; the derived ``lb_mode`` is additionally hoisted
    to its top-level response field, so every path (list, detail,
    create, update) exposes the same shape. The stored row is untouched
    (``__dict__`` writes, like the other response rewrites)."""
    from gpustack.routes.plugins import route_plugin_meta_keys

    plugin_keys = route_plugin_meta_keys()
    for item in items:
        meta = item.__dict__.get("meta") or getattr(item, "meta", None) or {}
        if any(k in meta for k in plugin_keys):
            item.__dict__["meta"] = {
                k: v for k, v in meta.items() if k not in plugin_keys
            }
        item.__dict__["lb_mode"] = meta.get(LB_MODE_META_KEY)


async def _apply_route_plugin_sections(session: AsyncSession, items: List[Any]) -> None:
    """Route-plugin response sections. Written through ``__dict__`` for
    the same reason as the effective-name rewrite: keep the instances
    clean of column-level dirt on rows that must not UPDATE."""
    if not items:
        return
    sections = await enrich_routes(items, session)
    for item in items:
        item.__dict__["plugins"] = sections.get(item.id) or None


async def _apply_target_plugin_sections(
    session: AsyncSession, items: List[Any]
) -> None:
    if not items:
        return
    sections = await enrich_targets(items, session)
    for item in items:
        item.__dict__["plugins"] = sections.get(item.id) or None


def _append_my_model_conditions(extra_conditions, target_class, visibility_filter):
    """Push the MyModel dedup subquery into ``extra_conditions`` and
    return ``None`` to signal the visibility filter has been absorbed
    into the subquery (don't double-apply on the outer query). For
    non-MyModel targets, return ``visibility_filter`` unchanged so the
    caller's downstream branch handles it as before.
    """
    if target_class is not MyModel:
        return visibility_filter
    extra_conditions.append(_my_model_dedup_condition(visibility_filter))
    return None


def _my_model_dedup_condition(visibility_filter):
    """Collapse multi-chain ``(user, route)`` rows down to one in the
    MyModel list path. The view emits one row per (user, route,
    granting-principal) chain by contract; without this, ``COUNT(*)``
    counts chains instead of routes and the page slice can drop chains
    arbitrarily.

    Ranking happens inside the visibility-filtered chain set —
    otherwise ``rn=1`` could land on a chain the caller's scope would
    have dropped, hiding the route entirely. ``MIN(via_principal_id)``
    is used as a deterministic tiebreak; the surviving ``via_*`` is
    arbitrary among the visible chains, matching the agreed semantics
    of "one row per route, via 任取一条". ``_get_model_route`` orders
    by the same key so detail and list agree on which chain to surface.
    """
    ranked = (
        select(
            MyModel.pid,
            func.row_number()
            .over(
                partition_by=[MyModel.id, MyModel.user_id],
                order_by=[col(MyModel.via_principal_id).asc()],
            )
            .label("rn"),
        )
        .where(visibility_filter if visibility_filter is not None else true())
        .subquery()
    )
    return col(MyModel.pid).in_(select(ranked.c.pid).where(ranked.c.rn == 1))


@router.get("/{id}", response_model=ModelRoutePublic, response_model_exclude_none=True)
async def get_model_route(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    return await _get_model_route(session=session, id=id, ctx=ctx)


async def _get_model_route(
    session: AsyncSession,
    id: int,
    target_class: Union[ModelRoute, MyModel] = ModelRoute,
    user_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
    ctx: Optional[TenantContext] = None,
    include_grants: bool = False,
    include_owner_prefix: bool = False,
):
    fields = {"id": id}
    if user_id is not None:
        fields["user_id"] = user_id
    if owner_principal_id is not None:
        fields["owner_principal_id"] = owner_principal_id

    # The MyModel view emits one row per (user, route, granting-principal)
    # chain; ``one_by_fields`` would .first() back an arbitrary row that
    # might be filtered out by the caller's context. Push the same
    # visibility predicate as the list path into the query, and order
    # by ``via_principal_id`` so the chain we surface here matches the
    # one ``_get_model_routes`` picked via ``ROW_NUMBER() ... ORDER BY
    # via_principal_id ASC`` (see :func:`_my_model_dedup_condition`).
    if target_class is MyModel and ctx is not None:
        vis = _my_model_visibility_sql(ctx)
        stmt = select(MyModel)
        for key, value in fields.items():
            stmt = stmt.where(getattr(MyModel, key) == value)
        if vis is not None:
            stmt = stmt.where(vis)
        stmt = stmt.order_by(col(MyModel.via_principal_id).asc())
        existing = (await session.exec(stmt.limit(1))).first()
    else:
        existing = await target_class.one_by_fields(
            session=session,
            fields=fields,
        )
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(f"ModelAccess with id '{id}' not found.")
    if ctx is not None and target_class is ModelRoute:
        if include_grants:
            if not await _model_route_visible_to_ctx(session, ctx, existing):
                raise NotFoundException(f"ModelAccess with id '{id}' not found.")
        else:
            assert_resource_visible(
                ctx,
                existing,
                not_found_message=f"ModelAccess with id '{id}' not found.",
            )
    await _apply_effective_name_to_my_models(
        session, [existing], enabled=include_owner_prefix
    )
    await _apply_route_plugin_sections(session, [existing])
    _strip_plugin_meta_keys([existing])
    return existing


@router.post(
    "",
    response_model=ModelRoutePublic,
    response_model_exclude_none=True,
)
async def create_model_route(
    session: SessionDep,
    ctx: TenantContextDep,
    input: ModelRouteCreate,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route.create", request) as audit:
        # Names are unique within their owning Org. The gateway emits an
        # owner-name prefix as the effective model name for non-platform
        # Orgs, so two Orgs can each have a route called "qwen3-0.6b"
        # without colliding in the AI proxy match rules.
        #
        # Resolve owner from the current Org context, falling back to the
        # platform Org for admin "All" mode. Routes are an Org-owned
        # resource — using the admin's USER-principal here would misalign
        # the route from its targets, since Models default to the platform
        # Org and trip the cross-Org check in ``_assert_target_tenant_aligned``.
        target_org_id = ctx.current_principal_id or platform_principal_id()
        audit.bind_tenant(target_org_id)
        existing = await ModelRoute.one_by_fields(
            session,
            {
                'deleted_at': None,
                "name": input.name,
                "owner_principal_id": target_org_id,
            },
        )
        if existing:
            raise AlreadyExistsException(
                message=f"Model route with name '{input.name}' already exists."
            )
        source = input.model_dump(exclude={"targets", "plugins"})
        # Same contract as an update: plugin-owned meta keys never come from
        # a client (``plugins.*`` is their only entrance), and the derived
        # lb_mode is server-side. On create nothing is carried over, so the
        # client's copy of either is simply dropped.
        source["meta"] = _merge_meta_update(None, source.get("meta")) or None
        targets = input.targets or []
        provider_ids = await _route_write_provider_ids(
            session, target_org_id, targets, input.plugins, route_name=input.name
        )
        # A new route has no row to lock yet; the providers are still locked
        # first, as on ``_lock_route``, before the targets are validated
        # against them. The commit ends the transaction of the name check
        # and the ownership read so the locks start a new one.
        await session.commit()
        await _lock_providers(session, provider_ids)
        await validate_targets(session, targets, route_owner_principal_id=target_org_id)
        source["owner_principal_id"] = target_org_id

        # Multi-tenant default: a non-platform Org's new route is scoped to
        # that Org via ALLOWED_PRINCIPALS with the owning Org auto-granted
        # below — `non_admin_user_models` matches it through the Org grant
        # in `model_route_principals`. The Default (platform) Org keeps
        # AUTHED — admin's shared catalog stays visible to every
        # authenticated user, and existing routes migrated to the platform
        # Org must keep working. Caller's explicit `access_policy` always
        # wins (and then manages its own principal grants via /principals).
        owner_org_id = source.get("owner_principal_id")
        is_platform_org = owner_org_id == platform_principal_id()
        org_scoped_default = (
            not is_platform_org
            and owner_org_id is not None
            and "access_policy" not in input.model_fields_set
        )
        if org_scoped_default:
            source["access_policy"] = AccessPolicyEnum.ALLOWED_PRINCIPALS

        try:
            route: ModelRoute = await ModelRoute.create(
                session=session, source=source, auto_commit=False
            )
            created_targets = await create_model_route_targets(
                session=session,
                route_id=route.id,
                route_name=route.name,
                targets=targets,
                auto_commit=False,
            )
            await _recount_route_targets(session, route, previous=frozenset())
            await _assert_consistent_lb_weights(session, route.id)
            # Auto-grant the owning Org so the defaulted ALLOWED_PRINCIPALS
            # route is visible to its members out of the box. Users can add
            # or remove principals afterward via /principals — the Org grant
            # is an ordinary row, not special-cased.
            if org_scoped_default:
                session.add(
                    ModelRoutePrincipalLink(
                        route_id=route.id,
                        principal_id=owner_org_id,
                    )
                )
            await _dispatch_route_hooks_or_400(session, "create", route, input.plugins)
            await session.commit()
            audit.record("committed", resource=route, related_targets=created_targets)
            # Target creation is the one write path with no UPDATED event of
            # its own (_notify_parents returns early on CREATED), so enqueue
            # the ai-proxy reconcile for the created model targets here.
            created_model_ids = {t.model_id for t in targets if t.model_id is not None}
            await _notify_ai_proxy_models(session, created_model_ids)
            await _refresh_route_lb_mode(session, route.id)
            await session.refresh(route)
            # Same response shape as the read path: plugin sections added,
            # plugin-owned meta keys hidden.
            await _apply_route_plugin_sections(session, [route])
            _strip_plugin_meta_keys([route])
            await revoke_model_access_cache(session=session)
            return route
        except InvalidException:
            # the plugin-section 400 from _dispatch_route_hooks_or_400,
            # already rolled back there
            raise
        except Exception as e:
            await session.rollback()
            raise InternalServerErrorException(
                f"Failed to create ModelAccess '{input.name}': {e}"
            )


def _provider_not_found(provider_id: int) -> NotFoundException:
    """The error for a target whose ModelProvider is not found.

    Args:
        provider_id: The target's provider_id.

    Returns:
        The exception to raise.
    """
    return NotFoundException(f"ModelProvider with id '{provider_id}' not found.")


def _decision_section_provider_id(plugins: Any) -> Optional[int]:
    """The providerId a write's decision-service section pins.

    Args:
        plugins: The write's ``plugins`` payload.

    Returns:
        The providerId, or None when the section does not pin one or fails
        validation; the plugin hook rejects an invalid section before it
        locks anything.
    """
    from gpustack.routes.plugins.decision_service.config import (
        DecisionServiceRouteConfig,
    )

    section = plugins.get("decision-service") if isinstance(plugins, dict) else None
    if not isinstance(section, dict):
        return None
    try:
        return DecisionServiceRouteConfig.model_validate(section).providerId
    except ValueError:
        return None


async def _route_write_provider_ids(
    session: AsyncSession,
    route_owner_principal_id: Optional[int],
    targets: Optional[Sequence[ModelRouteTargetUpdate]],
    plugins: Any = None,
    route_name: Optional[str] = None,
) -> Set[int]:
    """Providers a route write must lock before the route row.

    These are the providers of the written targets, which target validation
    checks the model name against, and the provider the decision-service
    section pins, which the decision plugin locks while validating it. Only
    providers the route's owner may target (``_target_tenant_aligned``) are
    returned: validation rejects any other provider, and the write must not
    hold another Org's provider row lock while it waits for its own route.

    A requested provider this read does not find is rejected here, with the
    error validation reports for it, before the write locks or writes
    anything. Validation after the route lock therefore only accepts
    providers this read found, so a provider created since is never locked
    after the route row.

    Ownership is read without a lock, and callers read it before the commit
    that starts their locking transaction. A locking read filtered by owner
    would still lock every row it scans on MySQL's REPEATABLE READ. A
    provider's owner is only set when the provider is created.

    Args:
        session: Database session of the caller's transaction.
        route_owner_principal_id: Owner of the written route.
        targets: Target items of the write.
        plugins: The write's ``plugins`` payload.
        route_name: Name the write gives the route, reported when the
            decision-service section's provider is not found.

    Returns:
        The provider ids, unordered.

    Raises:
        NotFoundException: A target's provider is not found.
        InvalidException: The decision-service section's provider is not
            found.
    """
    from gpustack.routes.plugins.decision_service.plugin import (
        invalid_provider_id_reason,
    )

    provider_ids = {
        target.provider_id for target in targets or [] if target.provider_id is not None
    }
    decision_provider_id = _decision_section_provider_id(plugins)
    if decision_provider_id is not None:
        provider_ids.add(decision_provider_id)
    if not provider_ids:
        return set()
    owners: Dict[int, Optional[int]] = dict(
        (
            await session.exec(
                select(ModelProvider.id, ModelProvider.owner_principal_id).where(
                    col(ModelProvider.id).in_(sorted(provider_ids))
                )
            )
        ).all()
    )
    for target in targets or []:
        if target.provider_id is not None and target.provider_id not in owners:
            raise _provider_not_found(target.provider_id)
    if decision_provider_id is not None and decision_provider_id not in owners:
        raise _route_section_error(
            route_name, invalid_provider_id_reason(decision_provider_id)
        )
    return {
        provider_id
        for provider_id, owner_principal_id in owners.items()
        if _target_tenant_aligned(route_owner_principal_id, owner_principal_id)
    }


async def _lock_providers(session: AsyncSession, provider_ids: Iterable[int]) -> None:
    """Lock provider rows in id order before targets are validated against them.

    A provider update locks the provider before it deletes the targets of
    the models it removes. A target written under this lock therefore
    either commits before that scan or validates against the provider's new
    model list. Route writes pass every provider they validate that their
    owner may target; ``_route_write_provider_ids`` rejects one it does not
    find before this runs. Rows deleted since that read are skipped;
    validation reports them.

    Args:
        session: Database session of the caller's transaction.
        provider_ids: The providers to lock.
    """
    await ModelProvider.all_by_ids(session, provider_ids, for_update=True, refresh=True)


async def _lock_route(
    session: AsyncSession,
    route_id: int,
    not_found_message: str,
    options: Optional[List] = None,
    provider_ids: Iterable[int] = (),
) -> ModelRoute:
    """Lock a route row before any of its targets are locked or written.

    Writers of providers, routes and route targets take row locks in one
    order: providers in id order, then the route, then its targets in id
    order. A route write locks the providers it validates targets against
    or pins in its decision-service section, through ``provider_ids``; only
    those its owner may target, read by ``_route_write_provider_ids`` before
    this is called. That read rejects a provider it does not find, so every
    provider row the write locks is locked here, before the route row. The
    provider update and delete paths lock the provider row before its
    targets. Any other order lets two concurrent writers deadlock.

    Callers check visibility on an unlocked read first, so a caller never
    locks a row it cannot see, and call this before they write anything.
    The caller's transaction then holds only reads, and this commits it, so
    the locks are the first statements of a new transaction. On MySQL's
    REPEATABLE READ a transaction reads one snapshot, taken at its first
    plain read. Taken after the locks, it includes every target write that
    committed while the caller waited for them, so the plain reads that
    follow (the route's target counters, the targets a route delete
    notifies about) see the route's current targets.

    Args:
        session: Database session of the caller's transaction.
        route_id: The route to lock.
        not_found_message: Message of the 404 when the route is gone.
        options: Loader options for the locked read.
        provider_ids: Providers to lock before the route.

    Returns:
        The route, reloaded under the row lock.
    """
    await session.commit()
    await _lock_providers(session, provider_ids)
    route = await ModelRoute.one_by_id(
        session=session,
        id=route_id,
        for_update=True,
        options=options,
        refresh=True,
    )
    if route is None or route.deleted_at is not None:
        raise NotFoundException(not_found_message)
    return route


@router.put(
    "/{id}",
    response_model=ModelRoutePublic,
    response_model_exclude_none=True,
)
async def update_model_route(
    id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    input: ModelRouteUpdate,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route.update", request, id) as audit:
        existing = await ModelRoute.one_by_id(
            session=session,
            id=id,
        )
        if not existing or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRoute with id '{id}' not found.")
        assert_resource_visible(
            ctx,
            existing,
            not_found_message=f"ModelRoute with id '{id}' not found.",
        )
        audit.bind_owner(existing)
        existing = await _lock_route(
            session,
            id,
            f"ModelRoute with id '{id}' not found.",
            provider_ids=await _route_write_provider_ids(
                session,
                existing.owner_principal_id,
                input.targets,
                input.plugins,
                route_name=input.name,
            ),
        )
        # Names are unique within their owning Org (effective name on the
        # gateway side carries the owner-name prefix for non-platform
        # Orgs).
        duplicated_name = await ModelRoute.one_by_fields(
            session,
            {
                'deleted_at': None,
                "name": input.name,
                "owner_principal_id": existing.owner_principal_id,
            },
        )
        if duplicated_name and duplicated_name.id != id:
            raise AlreadyExistsException(
                message=f"Model route with name '{input.name}' already exists."
            )
        existing_name = existing.name
        input_name = input.name
        input_data = input.model_dump(
            exclude={"targets", "plugins"}, include=input.model_fields_set
        )
        touched_targets = []
        try:
            if input.targets is not None:
                previous, touched_targets = await batch_handle_targets(
                    session=session,
                    route_id=existing.id,
                    route_name=existing.name,
                    targets=input.targets,
                    auto_commit=False,
                    new_route_name=input.name if input.name != existing.name else None,
                    route_owner_principal_id=existing.owner_principal_id,
                )
                await _recount_route_targets(session, existing, previous=previous)
            elif input.name != existing.name:
                # Rename only: the targets' configuration is unchanged, so carry
                # the new route name and keep their state; a ready target stays
                # routable under the new name without waiting for reconciliation.
                existing_targets = await ModelRouteTarget.all_by_field(
                    session=session,
                    field="route_id",
                    value=existing.id,
                    for_update=True,
                )
                for target in existing_targets:
                    if target.deleted_at is not None:
                        continue
                    await target.update(
                        session, {"route_name": input.name}, auto_commit=False
                    )
                    touched_targets.append(target)
                await _recount_route_targets(session, existing)
            # Merge after staging the new assignment boundary so an explicit
            # meta edit in the same request cannot restore the old value.
            if "meta" in input_data:
                input_data["meta"] = _merge_meta_update(
                    existing.meta, input_data["meta"]
                )
            await ModelRouteService(session).update(
                existing, source=input_data, auto_commit=False
            )
            await _dispatch_route_hooks_or_400(
                session, "update", existing, input.plugins
            )
            await session.commit()
            audit.record(
                "committed", resource=existing, related_targets=touched_targets
            )
            # batch_handle_targets creates new targets here too, and target
            # creation carries no UPDATED event of its own — same notify as
            # the create and add-targets paths (entries with no id are the
            # creates in this batch).
            if input.targets is not None:
                created_model_ids = {
                    t.model_id
                    for t in input.targets
                    if t.id is None and t.model_id is not None
                }
                await _notify_ai_proxy_models(session, created_model_ids)
            if existing_name != input_name:
                # After the commit, so a lookup made during the update cannot
                # leave the old or new name cached with the pre-rename result.
                await ModelRouteService(session).evict_route_caches(
                    existing, existing_name
                )
                await revoke_model_access_cache(session=session)
        except InvalidException:
            # the plugin-section 400 from _dispatch_route_hooks_or_400,
            # already rolled back there
            raise
        except Exception as e:
            # mirror the create path: plugin hooks and the commit can leave
            # the session dirty, and the rollback keeps a retried request
            # from inheriting a failed transaction
            await session.rollback()
            raise InternalServerErrorException(
                f"Failed to update ModelRoute '{id}': {e}"
            )
        return await _route_with_fresh_lb_mode(session, id)


@router.delete(
    "/{id}",
)
async def delete_model_route(
    id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route.delete", request, id) as audit:
        existing = await ModelRoute.one_by_id(session=session, id=id)
        if not existing or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRoute with id '{id}' not found.")
        assert_resource_visible(
            ctx,
            existing,
            not_found_message=f"ModelRoute with id '{id}' not found.",
        )
        audit.bind_owner(existing)
        # The cascade below writes the route row before its targets; the
        # route lock comes first so the targets are read after it.
        existing = await _lock_route(
            session,
            id,
            f"ModelRoute with id '{id}' not found.",
            options=[selectinload(ModelRoute.route_targets)],
        )
        try:
            await dispatch_route_hooks("delete", existing, None, session)
            await revoke_model_access_cache(session=session, model=existing)
            # The ORM cascade removes the targets without per-target events,
            # so the ai-proxy reference loss is enqueued here — the Model
            # controller owns the ai-proxy CR and rebuilds each affected
            # deployment's entry from its remaining references.
            deleted_model_ids = {
                target.model_id
                for target in existing.route_targets
                if target.model_id is not None
            }
            await ModelRouteService(session).delete(existing)
            audit.record("committed")
            await _notify_ai_proxy_models(session, deleted_model_ids)
        except Exception as e:
            # the plugin hook and the pre-delete reads can leave the session
            # dirty; the rollback keeps a later use of the request session
            # from failing with PendingRollbackError
            await session.rollback()
            raise InternalServerErrorException(
                f"Failed to delete ModelRoute '{id}': {e}"
            )


async def unset_fallback_target(
    session: AsyncSession,
    targets: Sequence[ModelRouteTarget],
    auto_commit: bool = False,
):
    """Clear the fallback role on the route's locked targets."""
    for target in targets:
        if target.fallback_status_codes is not None and target.deleted_at is None:
            target.fallback_status_codes = None
            await target.update(session=session, auto_commit=auto_commit)


@router.post(
    "/{id}/add-targets",
    response_model=List[ModelRouteTargetPublic],
    response_model_exclude_none=True,
)
async def add_model_route_targets(
    id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    targets: List[ModelRouteTargetUpdateItem],
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route.add_targets", request, id) as audit:
        route = await ModelRoute.one_by_id(session=session, id=id)
        if not route or route.deleted_at is not None:
            raise NotFoundException(f"ModelRoute with id '{id}' not found.")
        assert_resource_visible(
            ctx,
            route,
            not_found_message=f"ModelRoute with id '{id}' not found.",
        )
        audit.bind_owner(route)
        route = await _lock_route(
            session,
            id,
            f"ModelRoute with id '{id}' not found.",
            provider_ids=await _route_write_provider_ids(
                session, route.owner_principal_id, targets
            ),
        )
        previous, touched_targets = await batch_handle_targets(
            session=session,
            route_id=route.id,
            route_name=route.name,
            new_route_name=None,
            route_owner_principal_id=route.owner_principal_id,
            targets=targets,
            auto_commit=False,
        )
        try:
            await _recount_route_targets(session, route, previous=previous)
            await ModelRouteService(session=session).update(route, auto_commit=True)
            audit.record("committed", resource=route, related_targets=touched_targets)
            await session.commit()
            # New targets carry no UPDATED event of their own; enqueue the
            # ai-proxy reconcile for the created model targets (entries with
            # no id are the creates in this batch).
            created_model_ids = {
                t.model_id for t in targets if t.id is None and t.model_id is not None
            }
            await _notify_ai_proxy_models(session, created_model_ids)
            await _refresh_route_lb_mode(session, id)
            for target in touched_targets:
                await session.refresh(target)
            await _apply_target_plugin_sections(session, touched_targets)
            return touched_targets
        except Exception as e:
            raise InternalServerErrorException(
                f"Failed to add targets to ModelRoute '{id}': {e}"
            )


async def _assert_consistent_lb_weights(session: AsyncSession, route_id: int) -> None:
    """Reject a route whose non-fallback targets mix weighted and
    unweighted entries — LB cannot render that shape, and letting it
    through would only record lb_mode "invalid" asynchronously after a
    200. Validated on the post-write ROW state (staged, pre-commit), so
    every write path shares one truth: no client-field-presence
    inference, no divergence between what the check computes and what
    the write persists. Fallback targets never count: their weight
    column means nothing for the split."""
    targets = await ModelRouteTarget.all_by_field(session, "route_id", route_id)
    weights = [
        target.weight or 0
        for target in targets
        if target.deleted_at is None and not target.fallback_status_codes
    ]
    if weights and any(w > 0 for w in weights) and not all(w > 0 for w in weights):
        raise InvalidException(
            "either every target of a route carries a positive weight or "
            "none may — a mix leaves LB unable to render the route"
        )


async def _recount_route_targets(
    session: AsyncSession,
    route: ModelRoute,
    *,
    previous: Optional[Assignments] = None,
) -> None:
    """Set a route's derived target counters from the staged post-write rows.

    ``targets``/``ready_targets`` describe the target set, and the write
    path must commit them in the same transaction as the target rows it
    stages: the after-commit event publishes the row exactly as committed,
    and a pre-reconcile ``ready_targets`` (only recomputed later by
    ``ModelRouteController._sync_targets``) can reach watch-stream clients
    out of order and regress a route the REST API already reports ready.
    Reads the staged row state the same way ``_assert_consistent_lb_weights``
    does — the autoflush returns exactly the rows this transaction is about
    to commit.
    """
    targets = await ModelRouteTarget.all_by_field(session, "route_id", route.id)
    # soft-deleted rows linger in the table; they no longer count — the
    # same exclusion ``_assert_consistent_lb_weights`` above applies
    live_targets = [t for t in targets if t.deleted_at is None]
    if previous is not None and previous != assignments(live_targets):
        mark_assignment_change(route)
    route.targets = len(live_targets)
    route.ready_targets = len(
        [t for t in live_targets if t.state == TargetStateEnum.ACTIVE]
    )


async def batch_handle_targets(
    session: AsyncSession,
    route_id: int,
    route_name: str,
    targets: List[ModelRouteTargetUpdateItem],
    auto_commit: bool = True,
    new_route_name: Optional[str] = None,
    route_owner_principal_id: Optional[int] = None,
) -> Tuple[Assignments, List[ModelRouteTarget]]:
    """Apply a target batch and return the prior assignments and touched rows."""
    existing_targets = await ModelRouteTarget.all_by_field(
        session=session,
        field="route_id",
        value=route_id,
        for_update=True,
    )
    previous = assignments(existing_targets)
    existing_target_map = {target.id: target for target in existing_targets}
    invalid_target_ids = [
        target.id
        for target in targets
        if target.id is not None and target.id not in existing_target_map
    ]
    if len(invalid_target_ids) > 0:
        raise NotFoundException(
            f"ModelRouteTargets with ids '{', '.join(map(str, invalid_target_ids))}' not found."
        )
    to_delete_target_ids = [
        target.id
        for target in existing_targets
        if target.id not in [e.id for e in targets if e.id is not None]
    ]

    fallback_index = await validate_targets(
        session=session,
        targets=targets,
        route_owner_principal_id=route_owner_principal_id,
    )
    if fallback_index is not None:
        fallback_target = targets[fallback_index]
        if fallback_target.id is None:
            await unset_fallback_target(
                session, existing_targets, auto_commit=auto_commit
            )

    targets_to_return = []
    try:
        # Delete
        for target_id in to_delete_target_ids:
            target = existing_target_map[target_id]
            await dispatch_target_hooks("delete", target, None, session)
            await target.delete(session=session, auto_commit=auto_commit)

        # Update
        updated_targets = await update_model_route_targets(
            session=session,
            targets=targets,
            existing_target_map=existing_target_map,
            new_route_name=new_route_name,
            auto_commit=auto_commit,
        )
        targets_to_return.extend(updated_targets)

        # Create
        created_targets = await create_model_route_targets(
            session=session,
            route_id=route_id,
            route_name=new_route_name or route_name,
            targets=targets,
            auto_commit=auto_commit,
        )
        targets_to_return.extend(created_targets)
        # staged but uncommitted: the row state this reads is exactly
        # what the caller is about to commit
        await _assert_consistent_lb_weights(session, route_id)
    except InvalidException:
        # a 400 from the plugin-section dispatch or the weights check;
        # the caller's handler (or teardown) discards the staged writes
        raise
    except Exception as e:
        raise InternalServerErrorException(
            f"Failed to batch handle ModelRouteTargets: {e}"
        )

    return previous, targets_to_return


async def update_model_route_targets(
    session: AsyncSession,
    targets: List[ModelRouteTargetUpdateItem],
    existing_target_map: Dict[int, ModelRouteTarget],
    new_route_name: Optional[str] = None,
    auto_commit: bool = False,
) -> List[ModelRouteTarget]:
    to_update_target_map: Dict[int, ModelRouteTargetUpdateItem] = {
        target.id: target
        for target in targets
        if target.id is not None and target.id in existing_target_map
    }
    targets_to_return = []
    for id, existing_target in existing_target_map.items():
        if new_route_name is None and id not in to_update_target_map:
            continue
        to_compare_fields = {
            "route_name",
            "overridden_model_name",
            "weight",
            "model_id",
            "provider_id",
            "fallback_status_codes",
            "max_running_requests",
            "groups",
        }
        # Dump every compare field with its real value (including None) so the
        # before/after dicts compare symmetrically; ``exclude_none`` would hide
        # a field the update clears and register a phantom diff for one it sets.
        existing_dict = existing_target.model_dump(include=to_compare_fields)
        input_target = to_update_target_map.get(id, None)
        input_dict = {**existing_dict}
        if input_target is not None:
            # ``check_provider_or_model`` guarantees an update item sets exactly
            # one of model_id/provider_id, so the item fully determines the
            # target type. Pin both ids from the item so a model<->provider
            # switch clears the opposite id even when the client only sends the
            # new id (omitting, rather than nulling, the old one). Leaving both
            # set persists a row the schema validator rejects and never nulls
            # the stale column.
            input_dict["model_id"] = input_target.model_id
            input_dict["provider_id"] = input_target.provider_id
            type_switched = (input_target.model_id is None) != (
                existing_target.model_id is None
            )
            # ``overridden_model_name`` is type-coupled (a LoRA suffix for a
            # model target, the upstream model name for a provider target). On a
            # type switch the existing value belongs to the old kind and is
            # meaningless — often invalid — for the new one, so reset it from
            # the item (whose value the validator already vetted for the new
            # type) rather than preserving the stale value when the client
            # omits it.
            if type_switched:
                input_dict["overridden_model_name"] = input_target.overridden_model_name
            # For the remaining fields, honor exactly what the client sent:
            # apply a value the client provided (including an explicit None that
            # clears e.g. a LoRA override or a fallback config) and leave
            # fields the client omitted untouched (partial update).
            for field in to_compare_fields - {"model_id", "provider_id"}:
                if type_switched and field == "overridden_model_name":
                    continue
                if field in input_target.model_fields_set:
                    input_dict[field] = getattr(input_target, field)
        if new_route_name is not None:
            input_dict["route_name"] = new_route_name
        update_source = {}
        if existing_dict != input_dict:
            # A config-only edit (weight, fallback codes, groups, max
            # running requests) keeps the target's state: the model or
            # provider it points at is unchanged, so there is nothing to
            # revalidate. Flipping it UNAVAILABLE would drain the route's
            # destinations and tear down its gateway artifacts for one
            # reconcile pass. Only a changed model/provider reference needs
            # the controller to re-derive the state: a local-model target
            # goes UNAVAILABLE for revalidation, while a provider target has
            # no readiness to wait on and goes ACTIVE directly.
            model_id = input_dict.get("model_id")
            provider_id = input_dict.get("provider_id")
            model_changed = model_id != existing_dict.get("model_id")
            provider_changed = provider_id != existing_dict.get("provider_id")
            update_source.update(input_dict)
            if model_changed or provider_changed:
                update_source["state"] = (
                    TargetStateEnum.UNAVAILABLE
                    if model_id is not None
                    else TargetStateEnum.ACTIVE
                )
        if len(update_source) > 0:
            await existing_target.update(
                session=session, source=update_source, auto_commit=auto_commit
            )
            targets_to_return.append(existing_target)
        if input_target is not None:
            await _dispatch_target_hooks_or_400(
                session, "update", existing_target, input_target.plugins
            )

    return targets_to_return


async def create_model_route_targets(
    session: AsyncSession,
    route_id: int,
    route_name: str,
    targets: List[ModelRouteTargetUpdateItem],
    auto_commit: bool = True,
) -> List[ModelRouteTarget]:
    created_targets = []
    for target in targets:
        if target.id is not None:
            continue
        route_target = ModelRouteTarget.model_validate(
            {
                **target.model_dump(exclude={"plugins"}),
                "route_id": route_id,
                "name": route_name + "-" + secrets.token_hex(5),
                "route_name": route_name,
            }
        )
        if route_target.model_id is not None:
            route_target.state = TargetStateEnum.UNAVAILABLE
        route_target: ModelRouteTarget = await ModelRouteTarget.create(
            session=session, source=route_target, auto_commit=auto_commit
        )
        await _dispatch_target_hooks_or_400(
            session, "create", route_target, target.plugins
        )
        created_targets.append(route_target)
    if auto_commit:
        await session.commit()
        for target in created_targets:
            await session.refresh(target)
    return created_targets


def _target_tenant_aligned(
    route_owner_principal_id: Optional[int],
    target_owner_principal_id: Optional[int],
) -> bool:
    """Whether a route may target a resource; the rule
    ``_assert_target_tenant_aligned`` enforces.

    Args:
        route_owner_principal_id: Owner of the route, None for a route
            with no owner.
        target_owner_principal_id: Owner of the Model or ModelProvider,
            None for a resource with no owner.

    Returns:
        True when either has no owner or both have the same owner.
    """
    return (
        route_owner_principal_id is None
        or target_owner_principal_id is None
        or target_owner_principal_id == route_owner_principal_id
    )


def _assert_target_tenant_aligned(
    route_owner_principal_id: Optional[int],
    target_owner_principal_id: Optional[int],
    target_kind: str,
    target_id: int,
) -> None:
    """Routes are GPUStack's only cross-tenant sharing surface — a
    deployment (Model / ModelProvider) has no permission primitive of
    its own, so it lives within one Org's boundary and must only be
    referenced from routes in the same Org. Cross-Org targeting that
    bypasses this is a misconfiguration: usage attribution
    (``ModelUsage.owner_principal_id``) is sourced from the model's
    owner, so a cross-Org target silently drifts the row's tenant scope
    away from the route's caller.

    A NULL target owner (e.g. legacy provider rows that predate
    multi-tenancy) is treated as global and allowed everywhere — the
    strict rule kicks in only when the target explicitly carries an
    owner. A route with no owner (also legacy / platform fallback) is
    similarly skipped.
    """
    if _target_tenant_aligned(route_owner_principal_id, target_owner_principal_id):
        return
    raise InvalidException(
        f"{target_kind} {target_id} belongs to principal "
        f"{target_owner_principal_id}; a route owned by principal "
        f"{route_owner_principal_id} may only target resources in the "
        f"same Org. Cross-Org sharing must be done by exposing this Org's "
        f"own route (via access policy), not by retargeting across Orgs."
    )


async def validate_targets(
    session: SessionDep,
    targets: List[ModelRouteTargetUpdateItem],
    route_owner_principal_id: Optional[int] = None,
    sibling_targets: Optional[List[ModelRouteTarget]] = None,
) -> Optional[int]:
    from gpustack.routes.plugins.decision_service.providers import (
        is_decision_config,
        model_decision_image_input,
    )

    fallback_index: Optional[int] = None
    decision_provider_present = False
    declared_by_models: set = set()
    for index, target in enumerate(targets):
        if (
            target.fallback_status_codes is not None
            and len(target.fallback_status_codes) > 0
        ):
            if fallback_index is not None:
                raise InvalidException(
                    "Only one target can be set as fallback for status codes."
                )
            fallback_index = index
        if target.provider_id is not None:
            # Write paths lock the providers their route's owner may target
            # before they validate, the order documented on ``_lock_route``,
            # and reject a provider their ownership read did not find. This
            # read therefore returns a locked row from the identity map,
            # unless the provider was deleted since or belongs to another
            # Org; both are rejected below.
            provider = await ModelProvider.one_by_id(
                session=session, id=target.provider_id
            )
            if provider is None or provider.deleted_at is not None:
                raise _provider_not_found(target.provider_id)
            # A gpustack-lb-typesafe (Jev decision service) provider may be
            # a route target too: the decision contract is served through
            # the route as a passthrough provider, so the target validates
            # like any other provider target.
            if is_decision_config(provider.config):
                decision_provider_present = True
            validate_provider_model_name(provider, target.overridden_model_name)
            _assert_target_tenant_aligned(
                route_owner_principal_id,
                getattr(provider, "owner_principal_id", None),
                "ModelProvider",
                target.provider_id,
            )
        elif target.model_id is not None:
            model = await Model.one_by_id(session=session, id=target.model_id)
            if model is None or model.deleted_at is not None:
                raise NotFoundException(f"Model with id '{target.model_id}' not found.")
            declared_by_models.add(model_decision_image_input(model))
            _assert_target_tenant_aligned(
                route_owner_principal_id,
                getattr(model, "owner_principal_id", None),
                "Model",
                target.model_id,
            )
    await _assert_single_decision_image_contract(
        session,
        sibling_targets=sibling_targets,
        decision_provider_present=decision_provider_present,
        declared_by_models=declared_by_models,
    )
    return fallback_index


def validate_provider_model_name(
    provider: ModelProvider,
    model_name: str,
):
    supported_models = provider.models or []
    model_names = [model.name for model in supported_models]
    if model_name not in model_names:
        raise InvalidException(
            f"overridden_model_name '{model_name}' is not supported by provider '{provider.name}'. Supported models: {', '.join(model_names)}"
        )


def _target_stream_visibility(
    ctx: TenantContext,
) -> Callable[[Any], Union[bool, Awaitable[bool]]]:
    if bypass_tenant_filter(ctx):
        return lambda data: True

    visible = tenant_stream_filter(ctx, ModelRoute)
    # Parent snapshots use the shared cache's write invalidation and TTL.
    # Rebuild the index only when the snapshot changes; visibility is still
    # evaluated against this connection's tenant context for every event.
    snapshot: Any = None
    routes_by_id: Dict[int, Any] = {}

    async def parent_visible(data: Any) -> bool:
        nonlocal snapshot, routes_by_id
        route_id = getattr(data, "route_id", None)
        if route_id is None:
            return False
        routes = await ModelRoute.cached_all()
        if routes is not snapshot:
            routes_by_id = {route.id: route for route in routes}
            snapshot = routes
        parent = routes_by_id.get(route_id)
        return parent is not None and parent.deleted_at is None and visible(parent)

    return parent_visible


@target_router.get(
    "", response_model=ModelRouteTargetsPublic, response_model_exclude_none=True
)
async def get_model_route_targets(
    ctx: TenantContextDep,
    params: ModelRouteTargetListParams = Depends(),
    name: str = None,
    search: str = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    fields = {'deleted_at': None}
    if name:
        fields = {"name": name}

    ext_fields = params.model_dump(
        include={
            "route_id",
            "route_name",
            "model_id",
            "provider_id",
        },
        exclude_none=True,
    )
    fields.update(ext_fields)

    extra_conditions = []
    if not bypass_tenant_filter(ctx):
        extra_conditions.append(
            ModelRouteTarget.route_id.in_(
                select(ModelRoute.id).where(
                    ModelRoute.deleted_at.is_(None),
                    *tenant_list_conditions(ctx, ModelRoute),
                )
            )
        )

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                ModelRouteTarget,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                visibility_filter=_target_stream_visibility(ctx),
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        result = await ModelRouteTarget.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            order_by=params.order_by,
        )
        await _apply_target_plugin_sections(session, result.items)
        return result


@target_router.put(
    "/{id}",
    response_model=ModelRouteTargetPublic,
    response_model_exclude_none=True,
)
async def update_model_route_target(
    id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    input: ModelRouteTargetUpdateWithPlugins,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route_target.update", request, id) as audit:
        existing = await ModelRouteTarget.one_by_id(
            session=session,
            id=id,
        )
        if not existing or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRouteTarget with id '{id}' not found.")
        # Resolve the owning route's tenant so validate_targets can enforce
        # tenant alignment — a target swap (e.g. pointing at a different
        # model) must still satisfy "route and target share an Org".
        # ``assert_resource_visible`` collapses missing-row and not-visible
        # into a single ``ModelRouteTarget not found`` 404, so the caller
        # can't distinguish "parent route doesn't exist" from "parent route
        # belongs to another Org".
        parent_route = await ModelRoute.one_by_id(session=session, id=existing.route_id)
        assert_resource_visible(
            ctx,
            parent_route,
            not_found_message=f"ModelRouteTarget with id '{id}' not found.",
        )
        route_owner_principal_id = parent_route.owner_principal_id
        audit.bind_tenant(route_owner_principal_id)
        parent_route = await _lock_route(
            session,
            existing.route_id,
            f"ModelRouteTarget with id '{id}' not found.",
            provider_ids=await _route_write_provider_ids(
                session, route_owner_principal_id, [input]
            ),
        )
        # The route's targets, this one included, are locked and reloaded in
        # id order under the route lock: a provider write may have deleted
        # this target, or another write changed it, since the unlocked read.
        # The single target is validated against the route it joins, not in
        # isolation: a contract check that only saw this one item would let a
        # typesafe provider slip next to a vLLM decision deployment. Reading
        # the siblings under the same lock, the batch path's discipline, means
        # two target writes cannot both validate against the pre-mix set.
        route_targets = await ModelRouteTarget.all_by_field(
            session, "route_id", existing.route_id, for_update=True, refresh=True
        )
        existing = next((target for target in route_targets if target.id == id), None)
        if existing is None or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRouteTarget with id '{id}' not found.")
        siblings = [target for target in route_targets if target.id != id]
        # don't need to update fallback_status_codes here, handled in set-fallback target
        targets = [
            ModelRouteTargetUpdateItem.model_validate(
                {
                    **input.model_dump(),
                    "id": id,
                    "fallback_status_codes": existing.fallback_status_codes,
                    # PUT replaces the target, but a client written before
                    # ``groups`` existed sends the whole target without it. Keep
                    # the stored membership unless the request sets the field: a
                    # group's last member gone removes its matcher, and the
                    # requests it narrowed reach the rest of the pool. An
                    # explicit null or [] still clears it.
                    "groups": (
                        existing.groups
                        if "groups" not in input.model_fields_set
                        else input.groups
                    ),
                }
            )
        ]
        await validate_targets(
            session,
            targets,
            route_owner_principal_id=route_owner_principal_id,
            sibling_targets=siblings,
        )
        try:
            previous = assignments(route_targets)
            await update_model_route_targets(
                session=session,
                targets=targets,
                existing_target_map={id: existing},
                auto_commit=False,
            )
            # A target whose model/provider reference changed has its state
            # rewritten here (UNAVAILABLE for a model target pending
            # re-validation, ACTIVE for a provider one), so the route's
            # derived counters must follow in this same commit — the
            # after-commit event publishes the row as committed.
            await _recount_route_targets(session, parent_route, previous=previous)
            await ModelRouteService(session=session).update(
                parent_route, auto_commit=False
            )
            await _assert_consistent_lb_weights(session, existing.route_id)
            await session.commit()
            audit.record("committed", resource=existing)
        except InvalidException:
            await session.rollback()
            raise
        except Exception as e:
            await session.rollback()
            raise InternalServerErrorException(
                f"Failed to update ModelRouteTarget '{id}': {e}"
            )
        await _refresh_route_lb_mode(session, existing.route_id)
        result = await ModelRouteTarget.one_by_id(session=session, id=id)
        if result is not None:
            await _apply_target_plugin_sections(session, [result])
        return result


@target_router.delete(
    "/{id}",
)
async def delete_model_route_target(
    id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route_target.delete", request, id) as audit:
        existing = await ModelRouteTarget.one_by_id(
            session=session, id=id, options=[selectinload(ModelRouteTarget.model_route)]
        )
        if not existing or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRouteTarget with id '{id}' not found.")
        route = existing.model_route
        assert_resource_visible(
            ctx,
            route,
            not_found_message=f"ModelRouteTarget with id '{id}' not found.",
        )
        audit.bind_owner(route)
        route = await _lock_route(
            session,
            existing.route_id,
            f"ModelRouteTarget with id '{id}' not found.",
        )
        # Locked and reloaded after the route: a provider write may have
        # deleted this target since the unlocked read.
        existing = await ModelRouteTarget.one_by_id(
            session=session, id=id, for_update=True, refresh=True
        )
        if existing is None or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRouteTarget with id '{id}' not found.")
        try:
            await dispatch_target_hooks("delete", existing, None, session)
            await existing.delete(session=session, auto_commit=False)
            await _recount_route_targets(session, route)
            mark_assignment_change(route)
            await ModelRouteService(session=session).update(route, auto_commit=False)
            await session.commit()
            audit.record("committed", resource=existing)
            await _refresh_route_lb_mode(session, existing.route_id)
        except Exception as e:
            await session.rollback()
            raise InternalServerErrorException(
                f"Failed to delete ModelRouteTarget '{id}': {e}"
            )


@target_router.post(
    "/{id}/set-fallback",
    response_model=ModelRouteTargetPublic,
    response_model_exclude_none=True,
)
async def set_fallback_target(
    id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    input: SetFallbackTargetInput,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route_target.set_fallback", request, id) as audit:
        existing = await ModelRouteTarget.one_by_id(
            session=session,
            id=id,
            options=[selectinload(ModelRouteTarget.model_route)],
        )
        if not existing or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRouteTarget with id '{id}' not found.")
        assert_resource_visible(
            ctx,
            existing.model_route,
            not_found_message=f"ModelRouteTarget with id '{id}' not found.",
        )
        audit.bind_owner(existing.model_route)
        route = await _lock_route(
            session,
            existing.route_id,
            f"ModelRouteTarget with id '{id}' not found.",
        )
        targets = await ModelRouteTarget.all_by_field(
            session, "route_id", route.id, for_update=True, refresh=True
        )
        existing = next((target for target in targets if target.id == id), None)
        if existing is None or existing.deleted_at is not None:
            raise NotFoundException(f"ModelRouteTarget with id '{id}' not found.")
        if existing.fallback_status_codes == input.fallback_status_codes:
            audit.record("no_op", resource=existing)
            return existing
        try:
            previous = assignments(targets)
            if input.fallback_status_codes is not None:
                await unset_fallback_target(session, targets)
            existing.fallback_status_codes = input.fallback_status_codes
            if input.fallback_status_codes is None and not (existing.weight or 0):
                # Clearing the codes turns the row back into an LB candidate.
                # A fallback-only row typically carries weight 0 (meaningless
                # on the fallback path); kept as-is it would leave the route
                # with a weighted/unweighted mix that LB cannot render, and
                # the weight-consistency check below would reject the very
                # update that turns the fallback off. Restore the default
                # weight instead so the candidate classifies.
                if any(
                    target.deleted_at is None
                    and target.id != existing.id
                    and not target.fallback_status_codes
                    and (target.weight or 0) > 0
                    for target in targets
                ):
                    existing.weight = 100
            await existing.update(session=session, auto_commit=False)
            # clearing the codes turns the target back into an LB candidate
            # — the post-write shape must still classify
            await _assert_consistent_lb_weights(session, existing.route_id)
            if previous != assignments(targets):
                mark_assignment_change(route)
                await ModelRouteService(session).update(route, auto_commit=False)
            await session.commit()
            audit.record("committed", resource=existing)
            await _refresh_route_lb_mode(session, existing.route_id)
        except InvalidException:
            await session.rollback()
            raise
        except Exception as e:
            await session.rollback()
            raise InternalServerErrorException(
                f"Failed to set fallback status codes for ModelRouteTarget '{id}': {e}"
            )
        target = await ModelRouteTarget.one_by_id(session=session, id=id)
        # Same response shape as the other target endpoints: any plugin
        # owning a target section is represented in the response.
        if target is not None:
            await _apply_target_plugin_sections(session, [target])
        return target


async def _list_route_users(session, route_id: int) -> List[ModelUserAccessExtended]:
    """Build the OSS-facing access list for a route.

    User-only ACL rows live in ``model_route_principals`` with a
    ``principal_id`` referencing a USER-kind principal; we hop through
    ``principals`` to ``users`` so the response can carry display-only
    fields (``username`` / ``full_name`` / ``avatar_url``) without an
    extra round trip from the client.
    """
    # USER and Principal are the same table post-consolidation, so the
    # link join can go directly through ``User.id``.
    stmt = (
        select(User, ModelRoutePrincipalLink)
        .join(
            ModelRoutePrincipalLink,
            ModelRoutePrincipalLink.principal_id == User.id,
        )
        .where(
            ModelRoutePrincipalLink.route_id == route_id,
            User.kind == PrincipalType.USER,
        )
    )
    rows = (await session.exec(stmt)).all()
    return [
        ModelUserAccessExtended(
            id=user.id,
            username=user.name,
            full_name=user.display_name,
            avatar_url=user.avatar_url,
        )
        for user, _ in rows
    ]


async def _replace_route_user_principals(
    session, route_id: int, user_ids: List[int]
) -> None:
    """Replace the user-grant rows on a route with exactly ``user_ids``.

    Touches only rows whose principal is USER-kind — org / group
    grants attached via the ``ALLOWED_PRINCIPALS`` flow are left
    alone, even if this endpoint is called on the same route.
    """
    # After identity consolidation a USER's principal id IS the user's
    # id — no lookup needed.
    desired_principal_ids: Set[int] = set(user_ids) if user_ids else set()

    existing_stmt = (
        select(ModelRoutePrincipalLink)
        .join(Principal, Principal.id == ModelRoutePrincipalLink.principal_id)
        .where(
            ModelRoutePrincipalLink.route_id == route_id,
            Principal.kind == PrincipalType.USER,
        )
    )
    existing = list((await session.exec(existing_stmt)).all())
    existing_by_principal = {row.principal_id: row for row in existing}

    for principal_id, row in existing_by_principal.items():
        if principal_id not in desired_principal_ids:
            await session.delete(row)

    for principal_id in desired_principal_ids:
        if principal_id in existing_by_principal:
            continue
        session.add(
            ModelRoutePrincipalLink(
                route_id=route_id,
                principal_id=principal_id,
            )
        )


async def _list_route_principals(session, route_id: int) -> List[ModelPrincipalAccess]:
    """Every principal grant on a route (any kind), with the principal's
    name / display_name joined for display."""
    rows = list(
        (
            await session.exec(
                select(ModelRoutePrincipalLink).where(
                    ModelRoutePrincipalLink.route_id == route_id,
                    ModelRoutePrincipalLink.deleted_at.is_(None),
                )
            )
        ).all()
    )
    if not rows:
        return []
    principal_ids = {r.principal_id for r in rows}
    result = await session.exec(
        select(Principal).where(Principal.id.in_(principal_ids))
    )
    by_id = {p.id: p for p in result.all()}
    out: List[ModelPrincipalAccess] = []
    for r in rows:
        p = by_id.get(r.principal_id)
        out.append(
            ModelPrincipalAccess(
                principal_type=p.kind if p else PrincipalType.USER,
                principal_id=r.principal_id,
                principal_name=p.name if p else None,
                principal_display_name=p.display_name if p else None,
            )
        )
    return out


async def _validate_principals(session, principals: List[ModelPrincipalRef]) -> None:
    """Each ref must name an existing principal whose kind matches. Raises
    InvalidException otherwise. SYSTEM principals fail the kind check (no
    caller asks for kind=SYSTEM in an ACL grant)."""
    for ref in principals:
        target = await Principal.one_by_id(session, ref.principal_id)
        if not target or target.deleted_at is not None:
            raise InvalidException(message=f"Principal {ref.principal_id} not found")
        if target.kind != ref.principal_type:
            raise InvalidException(
                message=(
                    f"Principal {ref.principal_id} is a {target.kind.value}, "
                    f"not a {ref.principal_type.value}"
                )
            )


async def _replace_route_principals(
    session, route_id: int, principal_ids: List[int]
) -> None:
    """Replace the route's entire principal grant set with exactly
    ``principal_ids`` (any kind). Callers validate the refs first."""
    desired: Set[int] = set(principal_ids)

    existing = list(
        (
            await session.exec(
                select(ModelRoutePrincipalLink).where(
                    ModelRoutePrincipalLink.route_id == route_id,
                    ModelRoutePrincipalLink.deleted_at.is_(None),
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
            ModelRoutePrincipalLink(route_id=route_id, principal_id=principal_id)
        )


@router.get("/{id}/access", response_model=ModelAuthorizationList)
async def get_model_authorization_list(
    session: SessionDep, ctx: TenantContextDep, id: int
):
    model: ModelRoute = await ModelRoute.one_by_id(session, id)
    assert_resource_visible(ctx, model, not_found_message="Model not found")

    return ModelAuthorizationList(
        items=await _list_route_users(session, id),
        principals=await _list_route_principals(session, id),
        access_policy=model.access_policy,
    )


@router.post(
    "/{id}/access",
    response_model=ModelAuthorizationList,
)
async def add_model_authorization(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    access_request: ModelAuthorizationUpdate,
    request: Request = None,
):
    with ManagementAudit(ctx, "model_route.set_access", request, id) as audit:
        model = await ModelRoute.one_by_id(session, id)
        assert_resource_visible(ctx, model, not_found_message="Model not found")
        audit.bind_owner(model)

        # Two mutually exclusive grant surfaces (else = "don't touch grants",
        # e.g. a plain policy switch):
        #   * ``principals`` (preferred) replaces the FULL grant set, any
        #     kind. An empty list clears all grants.
        #   * ``users`` (deprecated) replaces only USER-kind grants.
        replace_principals = access_request.principals is not None
        replace_users = not replace_principals and access_request.users is not None

        # Validate up front so bad refs surface as 4xx, not the 500 wrapper
        # around the mutation block below.
        requested_user_ids = [u.id for u in (access_request.users or [])]
        if replace_principals:
            await _validate_principals(session, access_request.principals)
        elif replace_users and requested_user_ids:
            users = await User.all_by_fields(
                session=session,
                fields={},
                extra_conditions=[col(User.id).in_(requested_user_ids)],
            )
            existing_user_ids = {u.id for u in users}
            for req_id in requested_user_ids:
                if req_id not in existing_user_ids:
                    raise NotFoundException(message=f"User ID {req_id} not found")

        # Cache invalidation. The USER-list path can scope to the affected
        # users (previously + newly granted). Replacing arbitrary principals
        # (org / group) widens visibility unpredictably, so invalidate
        # broadly — as does any access_policy change.
        affected_user_ids: Optional[Set[int]] = None
        cache_model: Optional[ModelRoute] = None
        if replace_users:
            previous_users = await _list_route_users(session, id)
            affected_user_ids = {item.id for item in previous_users} | set(
                requested_user_ids
            )
            cache_model = model

        if (
            access_request.access_policy is not None
            and access_request.access_policy != model.access_policy
        ):
            model.access_policy = access_request.access_policy
            affected_user_ids = None
            cache_model = None

        try:
            if replace_principals:
                await _replace_route_principals(
                    session, id, [p.principal_id for p in access_request.principals]
                )
            elif replace_users:
                await _replace_route_user_principals(session, id, requested_user_ids)
            await revoke_model_access_cache(
                session=session,
                model=cache_model,
                extra_user_ids=affected_user_ids,
            )
            await ModelRouteService(session).update(model)
            audit.record("committed", resource=model)
        except Exception as e:
            await session.rollback()
            raise InternalServerErrorException(
                message=f"Failed to add model access: {e}"
            )

        return ModelAuthorizationList(
            items=await _list_route_users(session, id),
            principals=await _list_route_principals(session, id),
            access_policy=model.access_policy,
        )


@my_models_router.get("", response_model=ModelRoutesPublic)
async def get_my_models(
    ctx: TenantContextDep,
    params: ModelRouteListParams = Depends(),
    state: Optional[ModelStateFilterEnum] = Query(
        default=None,
        description="Filter by model state.",
    ),
    search: str = None,
    categories: Optional[List[str]] = Query(None, description="Filter by categories."),
):
    """List the model routes available to the calling user.

    Non-admin: read the ``non_admin_user_models`` view (one row per
    user × route × granting-principal) and partition it by the
    request's ``current_principal_id`` — Personal scope sees only
    USER/GROUP-mediated grants plus PUBLIC/AUTHED; Org act-as sees
    only grants tied to that Org plus PUBLIC/AUTHED.

    Platform admin: list the live ``model_routes`` table. With an Org
    context set, the act-as filter matches what a member of that Org
    would see; without one, return everything (the "All" view).
    """
    user = ctx.user
    user_id = None
    target_class = ModelRoute
    if not user.is_admin:
        target_class = MyModel
        user_id = user.id
    # Admin act-as: match what an org member would see (own + PUBLIC /
    # AUTHED + cross-tenant grants), not just routes whose ``owner`` is
    # this org. Admin "All" mode (no current_principal_id) keeps
    # bypassing tenant filters via ``include_grants`` returning [].

    return await _get_model_routes(
        params=params,
        search=search,
        categories=categories,
        state=state,
        target_class=target_class,
        user_id=user_id,
        ctx=ctx,
        include_grants=user.is_admin,
        include_owner_prefix=True,
    )


@my_models_router.get("/{id}", response_model=ModelRoutePublic)
async def get_my_model(
    session: SessionDep,
    id: int,
    ctx: TenantContextDep,
):
    user = ctx.user
    user_id = None
    target_class = ModelRoute
    if not user.is_admin:
        target_class = MyModel
        user_id = user.id

    return await _get_model_route(
        session=session,
        id=id,
        user_id=user_id,
        target_class=target_class,
        ctx=ctx,
        include_grants=user.is_admin,
        include_owner_prefix=True,
    )
