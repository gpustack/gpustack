"""Derive risk from target eligibility without inferring gateway traffic."""

from typing import Dict, List, Optional, Sequence

from sqlalchemy import Row, and_
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext, tenant_list_conditions
from gpustack.schemas.model_route_observations import (
    AttentionKind,
    DeploymentReplicas,
    ManagedRouteControl,
    RouteControl,
    RouteSummary,
)
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget, TargetStateEnum
from gpustack.schemas.models import Model
from gpustack.schemas.model_provider import ModelProvider
from gpustack.server.route_observations.assignment import ASSIGNMENT_KEY


async def target_groups(
    session: AsyncSession,
    owners: Dict[int, Optional[int]],
    *,
    ctx: TenantContext,
    include_names: bool = False,
    include_usage: bool = False,
) -> Dict[int, List[Row]]:
    """Recheck ownership against the parent before projecting child fields."""
    groups = {route_id: [] for route_id in owners}
    if not owners:
        return groups
    target = ModelRouteTarget
    statement = (
        select(
            target.route_id,
            target.id,
            target.created_at,
            target.overridden_model_name,
            *(
                [
                    col(ModelRoute.meta)[ASSIGNMENT_KEY]
                    .as_string()
                    .label("assignment_at")
                ]
                if include_usage
                else []
            ),
            col(Model.id).label("deployment_id"),
            col(ModelProvider.id).label("visible_provider_id"),
            Model.replicas,
            Model.ready_replicas,
            Model.roles,
            Model.role_status,
            target.model_id,
            target.provider_id,
            target.state,
            target.fallback_status_codes,
            ModelRoute.owner_principal_id,
            *([target.name] if include_names else []),
        )
        .select_from(target)
        .join(ModelRoute, ModelRoute.id == target.route_id)
        .outerjoin(
            Model,
            and_(
                Model.id == target.model_id,
                Model.deleted_at.is_(None),
                Model.owner_principal_id == ModelRoute.owner_principal_id,
                *tenant_list_conditions(ctx, Model),
            ),
        )
        .outerjoin(
            ModelProvider,
            and_(
                ModelProvider.id == target.provider_id,
                ModelProvider.deleted_at.is_(None),
                ModelProvider.owner_principal_id == ModelRoute.owner_principal_id,
                *tenant_list_conditions(ctx, ModelProvider),
            ),
        )
        .where(
            *tenant_list_conditions(ctx, ModelRoute),
            col(target.route_id).in_(owners.keys()),
            target.deleted_at.is_(None),
            ModelRoute.deleted_at.is_(None),
        )
    )
    for row in (await session.exec(statement)).all():
        if row.owner_principal_id == owners[row.route_id]:
            groups[row.route_id].append(row)
    return groups


def _replicas(row: Row) -> DeploymentReplicas:
    """Mirror the deployment page's modelReplicaCounts, including PD routers."""
    ready, total = row.ready_replicas, row.replicas
    if row.roles:
        if row.role_status is not None:
            ready = sum(role.ready for role in row.role_status.values())
            total = sum(role.desired for role in row.role_status.values())
        else:
            # Before the first reconciliation, only the role spec has the size.
            total = sum(role.replicas for role in row.roles)
    return DeploymentReplicas(
        model_id=row.deployment_id, ready_replicas=ready, replicas=total
    )


def _local_models(rows: Sequence[Row], *, backup: bool) -> Optional[Dict[int, Row]]:
    local = {}
    for row in rows:
        if bool(row.fallback_status_codes) != backup or row.model_id is None:
            continue
        if row.provider_id is not None or row.deployment_id != row.model_id:
            return None
        local[row.deployment_id] = row
    return local


def _deployments(
    rows: Sequence[Row], *, backup: bool
) -> Optional[List[DeploymentReplicas]]:
    local = _local_models(rows, backup=backup)
    if local is None:
        return None
    return [_replicas(local[model_id]) for model_id in sorted(local)]


def management_control(rows: Sequence[Row]) -> ManagedRouteControl:
    control = describe_control(rows)
    result = ManagedRouteControl.model_validate(control.model_dump())
    result.primary.deployments = _deployments(rows, backup=False)
    result.backup.deployments = _deployments(rows, backup=True)
    return result


def describe_control(targets: Sequence[Row]) -> RouteControl:
    """Count configured targets once, independently of their replica counts."""
    result = RouteControl()
    invalid = False
    for target in targets:
        pool = result.backup if target.fallback_status_codes else result.primary
        active = target.state == TargetStateEnum.ACTIVE
        if (target.model_id is None) == (target.provider_id is None):
            invalid = True
        elif target.model_id is not None:
            pool.local_total += 1
            pool.local_ready += int(active)
        else:
            pool.external_total += 1
            pool.external_enabled += int(active)
    result.flags = _flags(result, invalid)
    return result


def _flags(control: RouteControl, invalid: bool) -> List[str]:
    primary, backup = control.primary, control.backup
    flags = []
    if invalid or backup.total > 1:
        flags.append("invalid")
    if not primary.total and not backup.total:
        return flags or ["empty"]
    if not primary.total:
        flags.append("no_primary")
    if not primary.active and not backup.active:
        flags.append("no_ready_target")
    if primary.total and not primary.active:
        flags.append("primary_unready")
    elif primary.active < primary.total:
        flags.append("primary_partial")
    if backup.total and not backup.active:
        flags.append("backup_unready")
    if primary.external_enabled or backup.external_enabled:
        flags.append("external_unverified")
    return flags


def attention_kind(summary: RouteSummary) -> Optional[AttentionKind]:
    """Count configuration risks independently of on-demand traffic queries."""
    if any(flag != "external_unverified" for flag in summary.control.flags):
        return "control"
    return None
