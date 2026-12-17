from typing import Collection, Optional, Sequence

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.model_routes import (
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import Model, RoleNameEnum, get_backend
from gpustack.server.bus import Event, EventType
from gpustack.server.services import ModelRouteService
from gpustack.utils.model_meta import (
    apply_route_context_length,
    extract_context_length,
)

_NON_SERVING_ROLES = frozenset((RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR))
_MODEL_CONTEXT_SYNC_FIELDS = frozenset(("meta", "backend", "roles", "deleted_at"))


def _serving_backend(model: Model) -> Optional[str]:
    """Return the effective backend of a model's serving roles, or None if
    serving roles use multiple distinct backends."""
    roles = getattr(model, "roles", None) or []
    serving_roles = [r for r in roles if r.name not in _NON_SERVING_ROLES]
    if not serving_roles:
        return model.backend
    backends = {get_backend(model, role).strip().lower() for role in serving_roles}
    if len(backends) == 1:
        return next(iter(backends))
    return None


def _event_may_affect_context_length(event: Optional[Event]) -> bool:
    """Whether a ``Model`` event could change a route's derived context length.

    Matches ``notify_model_route_target``: bare events (empty ``changed_fields``)
    and coalesced ``changes_unknown`` events are treated conservatively as
    eligible, while fielded updates that only touch unrelated columns (e.g.
    ``ready_replicas`` or ``description``) are skipped.
    """
    if event is None or event.type != EventType.UPDATED:
        return True
    if not event.changed_fields or event.changes_unknown:
        return True
    return bool(set(event.changed_fields) & _MODEL_CONTEXT_SYNC_FIELDS)


async def derive_route_context_length(
    session: AsyncSession,
    route_id: int,
    live_targets: Optional[Sequence[ModelRouteTarget]] = None,
) -> Optional[int]:
    """Derive the effective context length from a route's live deployment targets.

    External ``ModelProvider`` targets carry no context-length metadata and are
    deliberately excluded so a mixed (deployment + provider) route publishes the
    conservative minimum across its managed deployments rather than exceeding
    what a local deployment can serve.

    Prefers ``ACTIVE`` deployment targets because only active targets serve
    traffic, falling back to all live deployment targets when none are active
    yet. Within the selected set, targets that do not report a context length
    are ignored and the minimum known value is returned, or ``None`` if no
    selected deployment target reports one (leaving any existing route value
    untouched).

    Args:
        session: Database session.
        route_id: Route id whose targets to inspect.
        live_targets: Optional pre-loaded live (non-deleted) targets for the
            route.

    Returns:
        Derived positive context length, or ``None`` when none of the selected
        deployment targets report one.
    """
    if live_targets is None:
        targets = await ModelRouteTarget.all_by_field(session, "route_id", route_id)
        live_targets = [t for t in targets if t.deleted_at is None]

    deployment_targets = [t for t in live_targets if t.model_id is not None]
    if not deployment_targets:
        return None

    model_ids = {t.model_id for t in deployment_targets}
    models = await Model.all_by_fields(
        session=session,
        fields={},
        extra_conditions=[Model.id.in_(model_ids)],
    )
    live_models = {m.id: m for m in models if m.deleted_at is None}
    live_deployment_targets = [
        t for t in deployment_targets if t.model_id in live_models
    ]
    if not live_deployment_targets:
        return None

    active_targets = [
        t for t in live_deployment_targets if t.state == TargetStateEnum.ACTIVE
    ]
    pool = active_targets if active_targets else live_deployment_targets

    context_lengths = []
    seen_model_ids = set()
    for target in pool:
        if target.model_id in seen_model_ids:
            continue
        seen_model_ids.add(target.model_id)
        model = live_models[target.model_id]
        ctx_len = extract_context_length(model.meta, _serving_backend(model))
        if ctx_len is not None:
            context_lengths.append(ctx_len)

    if not context_lengths:
        return None
    return min(context_lengths)


async def refresh_route_context_length(
    session: AsyncSession,
    route_id: int,
    live_targets: Optional[Sequence[ModelRouteTarget]] = None,
) -> bool:
    """Re-derive and persist context length in ``ModelRoute.meta`` on change.

    Args:
        session: Database session.
        route_id: Route id to refresh.
        live_targets: Optional pre-loaded live targets for the route.

    Returns:
        Whether ``ModelRoute.meta`` was updated.
    """
    current = await ModelRoute.one_by_id(session, route_id)
    if current is None or current.deleted_at is not None:
        return False

    derived_ctx = await derive_route_context_length(
        session, route_id, live_targets=live_targets
    )
    updated_meta, changed = apply_route_context_length(
        current.meta,
        derived_ctx,
    )
    if changed:
        await ModelRouteService(session).update(
            model_route=current,
            source={"meta": updated_meta},
            auto_commit=True,
        )
        return True
    return False


async def sync_target_routes_context_length(
    session: AsyncSession,
    model_id: int,
    exclude_route_ids: Optional[Collection[int]] = None,
    event: Optional[Event] = None,
) -> None:
    """Refresh context length on every live route targeting ``model_id``.

    Covers manually created routes (``created_model_id`` is ``None``) and
    multi-target routes created by another model, without modifying their
    ``categories`` or non-context ``meta`` keys.

    Args:
        session: Database session.
        model_id: Model id whose metadata or lifecycle changed.
        exclude_route_ids: Optional route ids already synchronized in the same
            reconcile pass to avoid redundant queries.
        event: Optional triggering model event used to skip updates whose
            changed fields cannot affect derived context length.
    """
    if not _event_may_affect_context_length(event):
        return
    excluded = set(exclude_route_ids or ())
    targets = await ModelRouteTarget.all_by_fields(
        session,
        fields={"model_id": model_id, "deleted_at": None},
    )
    route_ids = {
        t.route_id
        for t in targets
        if t.route_id is not None and t.route_id not in excluded
    }
    for route_id in sorted(route_ids):
        await refresh_route_context_length(session, route_id)
