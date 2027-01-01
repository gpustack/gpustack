import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy import and_, or_
from sqlalchemy.orm import selectinload
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.api.exceptions import BadRequestException
from gpustack.routes.plugins import dispatch_route_hooks, dispatch_target_hooks
from gpustack.schemas.models import (
    LoraListEntry,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelSpecBase,
)
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
    validate_model_route_name,
)
from gpustack.schemas.principals import platform_principal_id
from gpustack.server.services import ModelRouteService
from gpustack.utils.lora_model_source import (
    lora_route_name_for,
    normalized_lora_list,
)
from gpustack.utils.network import is_offline

logger = logging.getLogger(__name__)


async def load_model_routes(
    session: AsyncSession,
    model_ids: List[int],
    owner_principal_id: int,
    *,
    include_platform_adapters: bool = False,
) -> List[ModelRoute]:
    """Load routes created by the selected deployments and their live targets.

    A route may already be in the session with an empty noload collection.
    Refresh it so a rename or target edit is visible to reconciliation.
    """
    scope = ModelRoute.owner_principal_id == owner_principal_id
    if include_platform_adapters and owner_principal_id != platform_principal_id():
        # Shared or colliding children can remain in the platform Org. Only
        # follow the creating deployment's own live adapter binding.
        scope = or_(
            scope,
            and_(
                ModelRoute.owner_principal_id == platform_principal_id(),
                ModelRoute.route_targets.any(
                    and_(
                        ModelRouteTarget.deleted_at.is_(None),
                        ModelRouteTarget.model_id == ModelRoute.created_model_id,
                        ModelRouteTarget.overridden_model_name.is_not(None),
                    )
                ),
            ),
        )
    routes = await session.exec(
        select(ModelRoute)
        .where(
            ModelRoute.created_model_id.in_(model_ids),
            ModelRoute.deleted_at.is_(None),
            scope,
        )
        .options(
            selectinload(
                ModelRoute.route_targets.and_(ModelRouteTarget.deleted_at.is_(None))
            )
        )
        .execution_options(populate_existing=True)
    )
    return list(routes.all())


async def load_deployment_routes(
    session: AsyncSession, model: Model
) -> List[ModelRoute]:
    """Include a deployment's legacy platform bindings in lifecycle operations."""
    return await load_model_routes(
        session, [model.id], model.owner_principal_id, include_platform_adapters=True
    )


def is_primary_route(model: Model, route: ModelRoute) -> bool:
    """A route can serve the base model and an adapter at the same address."""
    if (
        route.owner_principal_id != model.owner_principal_id
        or route.created_model_id != model.id
    ):
        return False
    own_targets = [t for t in route.route_targets if t.model_id == model.id]
    if own_targets:
        return any(t.overridden_model_name is None for t in own_targets)
    # A primary edited in place can point entirely at other deployments.
    return route.name == model.name or ":" not in route.name


def has_primary_route(model: Model, routes: List[ModelRoute]) -> bool:
    """Only a deployment-created primary belongs to its export and overwrite."""
    return any(is_primary_route(model, route) for route in routes)


async def _has_manual_primary(session: AsyncSession, model: Model) -> bool:
    """A manual route can enable new adapters without becoming deployment-owned."""
    result = await session.exec(
        select(ModelRoute.id)
        .join(ModelRouteTarget, ModelRouteTarget.route_id == ModelRoute.id)
        .where(
            ModelRoute.created_model_id.is_(None),
            ModelRoute.owner_principal_id == model.owner_principal_id,
            ModelRoute.name == model.name,
            ModelRoute.deleted_at.is_(None),
            ModelRouteTarget.model_id == model.id,
            ModelRouteTarget.overridden_model_name.is_(None),
            ModelRouteTarget.deleted_at.is_(None),
        )
        .limit(1)
    )
    return result.first() is not None


def serves_other_targets(route: ModelRoute) -> bool:
    """Whether another deployment or a provider also uses this route."""
    return any(t.model_id != route.created_model_id for t in route.route_targets)


def _adapter_name(name: str) -> str:
    # Deployment names may contain colons. Adapter short names cannot.
    return name.rsplit(":", 1)[-1]


def _lora_description(base: str, name: str) -> str:
    return f"LoRA adapter {name!r} for base model {base}"


class LoraRoutePlan(NamedTuple):
    missing: Dict[str, LoraListEntry]
    renames: List[Tuple[ModelRoute, ModelRouteTarget, str]]
    removals: List[Tuple[ModelRoute, List[ModelRouteTarget]]]


def _adapter_targets(route: ModelRoute) -> List[ModelRouteTarget]:
    return [
        target
        for target in route.route_targets
        if target.model_id == route.created_model_id and target.overridden_model_name
    ]


def plan_lora_routes(routes: List[ModelRoute], desired: ModelSpecBase) -> LoraRoutePlan:
    """Match adapter targets within one deployment, independent of public aliases."""
    missing = {
        lora_route_name_for(desired.name, entry.lora_name.strip()): entry
        for entry in normalized_lora_list(desired)
    }
    by_adapter = {_adapter_name(name): name for name in missing}
    # Both generated addresses can exist while an old instance is draining.
    # Only a matching live binding in the same Org supersedes the old one.
    published = {
        (route.owner_principal_id, route.name)
        for route in routes
        for target in _adapter_targets(route)
        if target.overridden_model_name == route.name
    }
    renames, removals = [], []
    for route in routes:
        if not route.route_targets and route.name != desired.name and ":" in route.name:
            # A targetless child can reserve its address. A route retargeted
            # to another deployment is never evidence of a live adapter.
            if route.name in missing:
                missing.pop(route.name)
            elif _adapter_name(route.name) not in by_adapter:
                removals.append((route, []))
            continue
        removed = []
        for target in _adapter_targets(route):
            current = target.overridden_model_name
            name = by_adapter.get(_adapter_name(current))
            if not name:
                removed.append(target)
                continue
            missing.pop(name, None)
            if current == name:
                continue
            if (
                route.name == current
                and len(route.route_targets) == 1
                and (route.owner_principal_id, name) in published
            ):
                removed.append(target)
            else:
                renames.append((route, target, name))
        if removed:
            removals.append((route, removed))
    return LoraRoutePlan(missing, renames, removals)


class LoraRouteNameConflict(BadRequestException):
    """A route cannot be created for the adapter.

    Either another route already occupies its address in the Org, or the name
    is not one a route can hold. Both are the caller's to fix, and both are
    skipped rather than fatal when the reconciliation runs in the background.
    """


@asynccontextmanager
async def lora_route_savepoint(
    session: AsyncSession, model_id: int
) -> AsyncIterator[None]:
    """Isolate one background reconciliation without masking other failures."""
    try:
        async with session.begin_nested():
            yield
    except LoraRouteNameConflict as exc:
        logger.warning(
            "Skipping LoRA route reconciliation for model id=%s: %s",
            model_id,
            exc.message,
        )


def _require_route_name(route_name: str) -> None:
    """Refuse a name the route schema cannot hold, before the row is built.

    A route written with such a name fails validation deep in the write and
    comes back as a generic 500. The adapter name is the caller's to fix, so
    it is a 400 instead.
    """
    try:
        validate_model_route_name(route_name, field_name="lora_name")
    except ValueError as exc:
        # The class the savepoint already catches, so a stored name that
        # cannot be held is skipped by a background scan instead of aborting
        # it, while a request still gets its 400.
        raise LoraRouteNameConflict(
            message=(
                f"LoRA adapter name '{route_name}' cannot be used as a model "
                f"route: {exc}"
            )
        ) from exc


async def _check_lora_route_name(
    session: AsyncSession,
    model: Model,
    route_name: str,
    *,
    current_route_id: Optional[int] = None,
) -> None:
    _require_route_name(route_name)
    conflict = await ModelRoute.one_by_fields(
        session, {"name": route_name, "owner_principal_id": model.owner_principal_id}
    )
    # A case-insensitive lookup can return the route being renamed. Other
    # routes of the same deployment still count as conflicts.
    if conflict is not None and conflict.id != current_route_id:
        raise LoraRouteNameConflict(
            message=(
                f"LoRA route name {route_name!r} conflicts with existing "
                f"model route id={conflict.id}; choose a different "
                f"lora_name on base model {model.name!r}."
            )
        )


async def _retarget_lora(
    session: AsyncSession,
    model: Model,
    route: ModelRoute,
    target: ModelRouteTarget,
    desired_name: str,
    mounted_names: Set[str],
) -> bool:
    """Follow a deployment rename without replacing the route or its grants."""
    old_name = target.overridden_model_name
    old_address = route.name
    target_patch = {"overridden_model_name": desired_name}
    route_patch = {}
    # Only a generated, unshared name follows the deployment. An operator's
    # alias and the public address of other targets must remain stable.
    local = route.owner_principal_id == model.owner_principal_id
    if local and route.name == old_name and len(route.route_targets) == 1:
        await _check_lora_route_name(
            session, model, desired_name, current_route_id=route.id
        )
        route_patch["name"] = desired_name
        target_patch["route_name"] = desired_name
        if target.name == f"{old_name}-deployment":
            target_patch["name"] = f"{desired_name}-deployment"
    # Check the address during the user's write even if a running instance
    # still needs the old override. Cleanup rechecks it before switching.
    if old_name in mounted_names:
        return False
    if local:
        if (route.meta or {}).get("lora_name") == old_name:
            route_patch["meta"] = {**route.meta, "lora_name": desired_name}
        old_base, _, short_name = old_name.rpartition(":")
        if route.description == _lora_description(old_base, old_name):
            route_patch["description"] = _lora_description(model.name, desired_name)
        elif route.description == _lora_description(old_base, short_name):
            route_patch["description"] = _lora_description(model.name, short_name)

    if route_patch:
        await route.update(session, route_patch, auto_commit=False)
    await target.update(session, target_patch, auto_commit=False)
    await ModelRouteService(session).evict_route_caches(route, old_address, defer=True)
    return True


async def create_lora_model_routes(
    session: AsyncSession,
    model: Model,
    *,
    access_policy: AccessPolicyEnum,
    generic_proxy: bool,
    plan: Optional[LoraRoutePlan] = None,
) -> None:
    """Ensure one ModelRoute + ModelRouteTarget per entry in model.lora_list.

    Each route is owned by the base model's Org, like the base model's own
    route, so it is managed and addressed (``<owner-name>/<base>:<lora>``)
    in that Org.

    A retained adapter keeps its route, target and independent permissions.
    Raises LoraRouteNameConflict if another route in the same Org already
    uses the desired name.

    Caller commits the session; all writes use auto_commit=False.
    """
    if not model.lora_list:
        return
    if plan is None:
        routes = await load_deployment_routes(session, model)
        plan = plan_lora_routes(routes, model)
    if not plan.missing:
        return

    # Org-scoped models default to ALLOWED_PRINCIPALS; their routes are
    # made visible to the owning Org via a principal grant (see
    # ``create_model``). Owning a route does not make it visible to the
    # Org's members under that policy, and a LoRA child route is a separate
    # ACL subject, so it needs its own grant to match the base model's
    # visibility — auto-grant the owning (non-platform) Org on each newly
    # created route. Platform-owned or non-ALLOWED_PRINCIPALS routes get
    # nothing here.
    owner_org_id = model.owner_principal_id
    grant_owner_org = (
        access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
        and owner_org_id is not None
        and owner_org_id != platform_principal_id()
    )

    for route_name, entry in plan.missing.items():
        await _check_lora_route_name(session, model, route_name)

        model_route = ModelRoute(
            name=route_name,
            description=_lora_description(model.name, entry.lora_name),
            categories=model.categories or [],
            meta={
                "lora_name": entry.lora_name,
                "lora_repo_name": entry.lora_repo_name,
                "source": entry.source,
            },
            generic_proxy=generic_proxy,
            access_policy=access_policy,
            created_model_id=model.id,
            owner_principal_id=owner_org_id,
            targets=1,
            ready_targets=0,
        )
        model_route = await ModelRoute.create(session, model_route, auto_commit=False)
        await session.flush()

        if grant_owner_org:
            session.add(
                ModelRoutePrincipalLink(
                    route_id=model_route.id,
                    principal_id=owner_org_id,
                )
            )

        model_route_target = ModelRouteTarget(
            name=f"{route_name}-deployment",
            route_name=model_route.name,
            route_id=model_route.id,
            model_route=model_route,
            model=model,
            model_id=model.id,
            weight=100,
            state=TargetStateEnum.UNAVAILABLE,
            overridden_model_name=route_name,
        )
        await ModelRouteTarget.create(session, model_route_target, auto_commit=False)
        logger.info(
            f"Created LoRA model route {route_name!r} for base model {model.name!r}"
        )


async def reconcile_lora_model_routes(
    session: AsyncSession, model: Model, *, plan: Optional[LoraRoutePlan] = None
) -> None:
    """Maintain existing bindings even if the deployment has no primary.

    An overwrite supplies its plan after ensuring the primary exists. Other
    callers must check the saved routing choice before publishing adapters.
    """
    publish = plan is not None
    if plan is None:
        routes = await load_deployment_routes(session, model)
        plan = plan_lora_routes(routes, model)
        publish = has_primary_route(model, routes)
    if plan.missing and (publish or await _has_manual_primary(session, model)):
        await create_lora_model_routes(
            session,
            model,
            access_policy=model.access_policy,
            generic_proxy=model.generic_proxy,
            plan=plan,
        )
    if plan.removals or plan.renames:
        await _update_lora_targets(session, model, plan)


def is_lora_list_stale(model: Model) -> bool:
    """True if any RUNNING instance's `mounted_loras` differs from
    `model.lora_list`. Requires `model.instances` to be eager-loaded.
    """
    desired = {
        lora_route_name_for(model.name, entry.lora_name)
        for entry in normalized_lora_list(model)
    }
    for instance in getattr(model, "instances", None) or []:
        if instance.state != ModelInstanceStateEnum.RUNNING:
            continue
        mounted = {
            mount.lora_name
            for mount in (instance.mounted_loras or [])
            if mount.lora_name
        }
        if mounted != desired:
            return True
    return False


async def _mounted_lora_names(session: AsyncSession, model: Model) -> Set[str]:
    instances = await ModelInstance.all_by_fields(
        session,
        fields={"model_id": model.id, "deleted_at": None},
        extra_conditions=[ModelInstance.state == ModelInstanceStateEnum.RUNNING],
    )
    mounted_names: Set[str] = set()
    for instance in instances:
        if not instance.mounted_loras:
            continue
        stale, _ = is_offline(
            instance.updated_at, envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD
        )
        if stale:
            logger.debug(
                f"Ignoring stale RUNNING instance {instance.name} "
                f"(updated_at={instance.updated_at}) for mounted LoRA protection"
            )
            continue
        for mounted in instance.mounted_loras:
            if mounted.lora_name:
                mounted_names.add(mounted.lora_name)
    return mounted_names


async def delete_deployment_route(session: AsyncSession, route: ModelRoute) -> None:
    """Let each plugin clean up the whole route, including its target state."""
    await dispatch_route_hooks("delete", route, None, session)
    await ModelRouteService(session).delete(route, auto_commit=False)


async def _remove_lora_targets(
    session: AsyncSession,
    route: ModelRoute,
    targets: List[ModelRouteTarget],
    mounted_names: Set[str],
) -> bool:
    """Remove only obsolete, unmounted bindings, keeping other traffic intact."""
    if not route.route_targets and route.name in mounted_names:
        return False
    removed = [
        target
        for target in targets
        if target.overridden_model_name not in mounted_names
    ]
    if len(removed) == len(route.route_targets):
        await delete_deployment_route(session, route)
        return True
    if not removed:
        return False

    for target in removed:
        await dispatch_target_hooks("delete", target, None, session)
        await target.delete(session, auto_commit=False)
    removed_ids = {target.id for target in removed}
    kept = [target for target in route.route_targets if target.id not in removed_ids]
    await route.update(
        session,
        {
            "targets": len(kept),
            "ready_targets": sum(t.state == TargetStateEnum.ACTIVE for t in kept),
        },
        auto_commit=False,
    )
    await ModelRouteService(session).evict_route_caches(route, defer=True)
    return True


async def cleanup_orphan_lora_routes(
    session: AsyncSession,
    model: Model,
) -> bool:
    """Retry deferred changes when an instance stops.

    A name taken while the instance was running must not interrupt status
    and endpoint sync. Return whether the controller needs to commit.
    """
    routes = await load_deployment_routes(session, model)
    plan = plan_lora_routes(routes, model)
    if not plan.removals and not plan.renames:
        return False
    async with lora_route_savepoint(session, model.id):
        return await _update_lora_targets(session, model, plan)
    return False


async def _update_lora_targets(
    session: AsyncSession, model: Model, plan: LoraRoutePlan
) -> bool:
    mounted_names = await _mounted_lora_names(session, model)
    changed = False
    for route, target, desired_name in plan.renames:
        changed |= await _retarget_lora(
            session, model, route, target, desired_name, mounted_names
        )
    for route, targets in plan.removals:
        changed |= await _remove_lora_targets(session, route, targets, mounted_names)
    return changed
