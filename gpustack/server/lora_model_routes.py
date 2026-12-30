import logging
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy.orm import selectinload
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.api.exceptions import BadRequestException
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
    session: AsyncSession, model_ids: List[int], owner_principal_id: int
) -> List[ModelRoute]:
    """Load the selected deployments' routes and live targets in their Org.

    A route may already be in the session with an empty noload collection.
    Refresh it so a rename or target edit is visible to reconciliation.
    """
    routes = await session.exec(
        select(ModelRoute)
        .where(
            ModelRoute.created_model_id.in_(model_ids),
            ModelRoute.owner_principal_id == owner_principal_id,
            ModelRoute.deleted_at.is_(None),
        )
        .options(
            selectinload(
                ModelRoute.route_targets.and_(ModelRouteTarget.deleted_at.is_(None))
            )
        )
        .execution_options(populate_existing=True)
    )
    return list(routes.all())


def lora_names(route: ModelRoute, model_name: str) -> Set[str]:
    """Return the creating deployment's LoRA overrides, empty for a primary.

    Other deployments can share the route. Only the creator's targets identify
    its role, and a plain target takes precedence over any adapter targets.
    """
    overrides = {
        target.overridden_model_name
        for target in route.route_targets
        if target.model_id == route.created_model_id
    }
    if overrides:
        return set() if None in overrides else overrides
    # Without a creator target the generated name is the only evidence left.
    if route.name != model_name and ":" in route.name:
        return {route.name}
    return set()


def has_primary_route(model: Model, routes: List[ModelRoute]) -> bool:
    """A primary serves the deployment itself, independent of its public name."""
    return any(not lora_names(route, model.name) for route in routes)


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
    dropped: List[ModelRoute]


def plan_lora_routes(routes: List[ModelRoute], desired: ModelSpecBase) -> LoraRoutePlan:
    """Match adapters within one deployment by short name, even across renames.

    A public route alias is independent of the adapter the engine serves.
    Only the creating deployment's live targets can follow a prefix change.
    """
    missing = {
        lora_route_name_for(desired.name, entry.lora_name.strip()): entry
        for entry in normalized_lora_list(desired)
    }
    by_adapter = {_adapter_name(name): name for name in missing}
    renames, dropped = [], []
    for route in routes:
        names = lora_names(route, desired.name)
        if not names:
            continue
        matches = {
            name: by_adapter[_adapter_name(name)]
            for name in names
            if _adapter_name(name) in by_adapter
        }
        if not matches:
            dropped.append(route)
            continue
        for name in matches.values():
            missing.pop(name, None)
        for target in route.route_targets:
            if target.model_id != route.created_model_id:
                continue
            current = target.overridden_model_name
            new_name = matches.get(current)
            if new_name and new_name != current:
                renames.append((route, target, new_name))
    return LoraRoutePlan(missing, renames, dropped)


class LoraRouteNameConflict(BadRequestException):
    """A different route already occupies the adapter's address in its Org."""


async def _check_lora_route_name(
    session: AsyncSession,
    model: Model,
    route_name: str,
    *,
    current_route_id: Optional[int] = None,
) -> None:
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
) -> None:
    """Follow a deployment rename without replacing the route or its grants."""
    old_name = target.overridden_model_name
    old_address = route.name
    target_patch = {"overridden_model_name": desired_name}
    route_patch = {}
    # Only a generated, unshared name follows the deployment. An operator's
    # alias and the public address of other targets must remain stable.
    if route.name == old_name and len(route.route_targets) == 1:
        await _check_lora_route_name(
            session, model, desired_name, current_route_id=route.id
        )
        route_patch["name"] = desired_name
        target_patch["route_name"] = desired_name
        if target.name == f"{old_name}-deployment":
            target_patch["name"] = f"{desired_name}-deployment"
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


async def _platform_adapters(session: AsyncSession, model_id: int) -> Set[str]:
    """Adapters this deployment already publishes through the platform Org.

    A shared child or a name collision can keep a deployment's route in the
    platform Org. Read only the deployment's own overrides so reconciliation
    neither modifies those routes nor republishes them with default grants.
    """
    names = await session.exec(
        select(ModelRouteTarget.overridden_model_name)
        .join(ModelRoute, ModelRoute.id == ModelRouteTarget.route_id)
        .where(
            ModelRoute.owner_principal_id == platform_principal_id(),
            ModelRoute.created_model_id == model_id,
            ModelRoute.deleted_at.is_(None),
            ModelRouteTarget.model_id == model_id,
            ModelRouteTarget.deleted_at.is_(None),
            ModelRouteTarget.overridden_model_name.is_not(None),
        )
    )
    return {_adapter_name(name) for name in names}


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
        routes = await load_model_routes(session, [model.id], model.owner_principal_id)
        plan = plan_lora_routes(routes, model)
    if not plan.missing:
        return
    platform_adapters = set()
    if model.owner_principal_id != platform_principal_id():
        platform_adapters = await _platform_adapters(session, model.id)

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
        if _adapter_name(route_name) in platform_adapters:
            continue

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
    """Sync adapters for routed deployments.

    An overwrite supplies its plan after ensuring the primary exists. Other
    callers must check the saved routing choice before publishing adapters.
    """
    if plan is None:
        routes = await load_model_routes(session, [model.id], model.owner_principal_id)
        if not has_primary_route(model, routes):
            return
        plan = plan_lora_routes(routes, model)
    await create_lora_model_routes(
        session,
        model,
        access_policy=model.access_policy,
        generic_proxy=model.generic_proxy,
        plan=plan,
    )
    await cleanup_orphan_lora_routes(session, model, plan=plan)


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


async def cleanup_orphan_lora_routes(
    session: AsyncSession,
    model: Model,
    *,
    plan: Optional[LoraRoutePlan] = None,
) -> bool:
    """Retarget or remove obsolete overrides once no live instance uses them.

    An instance may keep serving the old name until it restarts. The instance
    controller retries on stop. Return whether the caller needs to commit.
    """
    if plan is None:
        routes = await load_model_routes(session, [model.id], model.owner_principal_id)
        plan = plan_lora_routes(routes, model)
    orphans = [route for route in plan.dropped if not serves_other_targets(route)]
    if not orphans and not plan.renames:
        return False

    mounted_names = await _mounted_lora_names(session, model)
    changed = False
    for route, target, desired_name in plan.renames:
        if target.overridden_model_name in mounted_names:
            continue
        await _retarget_lora(session, model, route, target, desired_name)
        changed = True

    service = ModelRouteService(session)
    for route in orphans:
        if not mounted_names.isdisjoint(lora_names(route, model.name)):
            logger.debug(
                f"Skip cleanup of LoRA route {route.name!r}: still mounted on a running instance"
            )
            continue
        await service.delete(route, auto_commit=False)
        changed = True
        logger.info(
            f"Removed orphan LoRA model route {route.name!r} for base model "
            f"{model.name!r} (no longer in lora_list and not mounted)"
        )
    return changed
