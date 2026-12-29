from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from time import monotonic
from typing import Any, Dict, Iterator, List, Optional, Tuple
import asyncio
from fastapi import APIRouter, Query
from sqlmodel import desc, distinct, select, func, col, and_, or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.common import DatabaseId, ItemList
from gpustack.schemas.dashboard import (
    CurrentSystemLoad,
    HistorySystemLoad,
    ModelSummary,
    ModelUsageStats,
    ModelUsageSummary,
    ModelUsageUserSummary,
    ResourceClaim,
    ResourceCounts,
    SystemLoadSummary,
    SystemSummary,
    TimeSeriesData,
)
from gpustack.api.exceptions import ForbiddenException
from gpustack.api.tenant import TenantContext, assert_cluster_visible
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import OrgRole
from gpustack.schemas.system_load import SystemLoad
from gpustack.schemas.users import User
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.schemas import Worker, Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import event_bus
from gpustack.server.cache import register_cache_clear_hook
from gpustack.server.cluster_load import (
    fresh_worker_cache_session,
    has_warm_worker_cache,
    raw_worker_status_text_column,
    resolve_worker_statuses,
    session_dialect_name,
    worker_cache_version,
)
from gpustack.server.system_load import summarize_worker_rows

router = APIRouter()

_DASHBOARD_WORKER_SUMMARY: ContextVar[
    Optional[
        Dict[Tuple[Optional[int], Optional[int]], Tuple[int, int, List[SystemLoad]]]
    ]
] = ContextVar("_DASHBOARD_WORKER_SUMMARY", default=None)

_DASHBOARD_WORKER_SUMMARY_TTL_SECONDS = 5.0
_DASHBOARD_WORKER_SUMMARY_LARGE_TTL_SECONDS = 10.0
_DASHBOARD_WORKER_SUMMARY_LARGE_MIN_WORKERS = 500
_DASHBOARD_WORKER_SUMMARY_CACHE_MIN_WORKERS = 100
_DASHBOARD_WORKER_SUMMARY_TTL_CACHE: Dict[
    Tuple[Optional[int], Optional[int]], Tuple[float, Tuple[int, int, List[SystemLoad]]]
] = {}
_DASHBOARD_WORKER_SUMMARY_LOCKS: Dict[
    Tuple[int, Tuple[Optional[int], Optional[int]]], asyncio.Lock
] = {}


def _dashboard_summary_lock(
    cache_key: Tuple[Optional[int], Optional[int]],
) -> asyncio.Lock:
    loop_key = (id(asyncio.get_running_loop()), cache_key)
    lock = _DASHBOARD_WORKER_SUMMARY_LOCKS.get(loop_key)
    if lock is None:
        if len(_DASHBOARD_WORKER_SUMMARY_LOCKS) >= 64:
            for stale_key in [
                k
                for k, existing in _DASHBOARD_WORKER_SUMMARY_LOCKS.items()
                if not existing.locked()
            ]:
                _DASHBOARD_WORKER_SUMMARY_LOCKS.pop(stale_key, None)
        lock = asyncio.Lock()
        _DASHBOARD_WORKER_SUMMARY_LOCKS[loop_key] = lock
    return lock


def _dashboard_summary_ttl(summary: Tuple[int, int, List[SystemLoad]]) -> float:
    if summary[0] >= _DASHBOARD_WORKER_SUMMARY_LARGE_MIN_WORKERS:
        return _DASHBOARD_WORKER_SUMMARY_LARGE_TTL_SECONDS
    return _DASHBOARD_WORKER_SUMMARY_TTL_SECONDS


def invalidate_dashboard_worker_summary_cache() -> None:
    """Clear the short-TTL dashboard worker summary cache."""
    _DASHBOARD_WORKER_SUMMARY_TTL_CACHE.clear()


def _invalidate_dashboard_summary_on_worker_event(_event: Any) -> None:
    invalidate_dashboard_worker_summary_cache()


register_post_commit_hook("worker", _invalidate_dashboard_summary_on_worker_event)
event_bus.add_remote_event_listener(
    "worker", _invalidate_dashboard_summary_on_worker_event
)
register_cache_clear_hook(invalidate_dashboard_worker_summary_cache)


@contextmanager
def _dashboard_worker_summary_scope() -> Iterator[None]:
    """Share one raw Worker projection between get_resource_counts and get_system_load."""
    token = _DASHBOARD_WORKER_SUMMARY.set({})
    try:
        yield
    finally:
        _DASHBOARD_WORKER_SUMMARY.reset(token)


async def _load_dashboard_worker_summary(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
) -> Tuple[int, int, List[SystemLoad]]:
    cache = _DASHBOARD_WORKER_SUMMARY.get()
    cache_key = (cluster_id, owner_principal_id)
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    ttl_entry = _DASHBOARD_WORKER_SUMMARY_TTL_CACHE.get(cache_key)
    if ttl_entry is not None and (monotonic() - ttl_entry[0]) < _dashboard_summary_ttl(
        ttl_entry[1]
    ):
        summary = ttl_entry[1]
        if cache is not None:
            cache[cache_key] = summary
        return summary

    async with _dashboard_summary_lock(cache_key):
        ttl_entry = _DASHBOARD_WORKER_SUMMARY_TTL_CACHE.get(cache_key)
        if ttl_entry is not None and (
            monotonic() - ttl_entry[0]
        ) < _dashboard_summary_ttl(ttl_entry[1]):
            summary = ttl_entry[1]
            if cache is not None:
                cache[cache_key] = summary
            return summary

        async with fresh_worker_cache_session(session) as (
            read_session,
            captured_version,
        ):
            if (
                session_dialect_name(read_session) is not None
                and has_warm_worker_cache()
            ):
                stmt = select(
                    Worker.id, Worker.updated_at, Worker.cluster_id, Worker.state
                )
                if cluster_id is not None:
                    stmt = stmt.where(Worker.cluster_id == cluster_id)
                if owner_principal_id is not None:
                    stmt = stmt.where(Worker.owner_principal_id == owner_principal_id)
                light_rows = (
                    await read_session.exec(stmt.execution_options(autoflush=False))
                ).all()
                statuses_by_id = await resolve_worker_statuses(
                    read_session, [(row[0], row[1]) for row in light_rows]
                )
                rows = [
                    (row[2], row[3], statuses_by_id.get(row[0])) for row in light_rows
                ]
            else:
                stmt = select(
                    Worker.cluster_id, Worker.state, raw_worker_status_text_column()
                )
                if cluster_id is not None:
                    stmt = stmt.where(Worker.cluster_id == cluster_id)
                if owner_principal_id is not None:
                    stmt = stmt.where(Worker.owner_principal_id == owner_principal_id)
                rows = (
                    await read_session.exec(stmt.execution_options(autoflush=False))
                ).all()
        if len(rows) > 100:
            summary = await asyncio.to_thread(summarize_worker_rows, rows)
        else:
            summary = summarize_worker_rows(rows)
        if (
            captured_version is not None
            and worker_cache_version() == captured_version
            and summary[0] > _DASHBOARD_WORKER_SUMMARY_CACHE_MIN_WORKERS
        ):
            _DASHBOARD_WORKER_SUMMARY_TTL_CACHE[cache_key] = (monotonic(), summary)
        else:
            _DASHBOARD_WORKER_SUMMARY_TTL_CACHE.pop(cache_key, None)
    if cache is not None:
        cache[cache_key] = summary
    return summary


def _resolve_dashboard_scope(ctx: TenantContext) -> Optional[int]:
    """Owner-principal id to scope dashboard queries by, or None for
    unscoped (platform-wide).

    - Platform admin in "All" mode (no current_principal_id) → None,
      every helper aggregates across the platform like before.
    - Platform admin acting inside an Org context → that org id, so
      admins see the same per-org view their Org owners see.
    - Org owner of the current Org → that org id.
    - Anyone else → ForbiddenException.

    The org-owner branch intentionally excludes Personal scope: org_role
    is only set for real ORG memberships, never for a user's own
    USER-principal, so `ctx.org_role == OrgRole.OWNER` already rules
    Personal out.
    """
    if ctx.is_platform_admin:
        return ctx.current_principal_id
    if ctx.current_principal_id is not None and ctx.org_role == OrgRole.OWNER:
        return ctx.current_principal_id
    raise ForbiddenException(message="Insufficient permission to view the dashboard")


@router.get("")
async def dashboard(
    session: SessionDep,
    ctx: TenantContextDep,
    cluster_id: Optional[DatabaseId] = None,
):
    # Cluster visibility grants infrastructure statistics. Model activity
    # requires dashboard permissions and is scoped to the caller's tenant.
    if cluster_id is not None:
        cluster = await Cluster.one_by_id(session, cluster_id)
        assert_cluster_visible(ctx, cluster, not_found_message="Cluster not found")

    try:
        owner_principal_id = _resolve_dashboard_scope(ctx)
    except ForbiddenException:
        if cluster_id is None:
            raise
        owner_principal_id = None
        model_usage = ModelUsageSummary(
            api_request_history=[],
            prompt_token_history=[],
            completion_token_history=[],
            top_users=[],
        )
        active_models = []
    else:
        model_usage = await get_model_usage_summary(
            session, cluster_id, owner_principal_id
        )
        active_models = await get_active_models(session, cluster_id, owner_principal_id)

    infrastructure_owner_id = owner_principal_id if cluster_id is None else None
    with _dashboard_worker_summary_scope():
        resource_counts = await get_resource_counts(
            session, cluster_id, infrastructure_owner_id
        )
        system_load = await get_system_load(
            session, cluster_id, infrastructure_owner_id
        )
    summary = SystemSummary(
        cluster_id=cluster_id,
        resource_counts=resource_counts,
        system_load=system_load,
        model_usage=model_usage,
        active_models=active_models,
    )

    return summary


async def get_resource_counts(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
) -> ResourceCounts:
    cluster_count = None
    if cluster_id is None:
        cluster_stmt = select(func.count(Cluster.id)).where(
            Cluster.deleted_at.is_(None)
        )
        if owner_principal_id is not None:
            cluster_stmt = cluster_stmt.where(
                Cluster.owner_principal_id == owner_principal_id
            )
        cluster_count = (await session.exec(cluster_stmt)).one()

    worker_count, gpu_count, _ = await _load_dashboard_worker_summary(
        session, cluster_id, owner_principal_id
    )

    model_stmt = select(func.count(Model.id))
    instance_stmt = select(func.count(ModelInstance.id))
    if cluster_id is not None:
        model_stmt = model_stmt.where(Model.cluster_id == cluster_id)
        instance_stmt = instance_stmt.where(ModelInstance.cluster_id == cluster_id)
    if owner_principal_id is not None:
        # `owner_principal_id` is denormalized onto Worker, Model, and
        # ModelInstance, so the per-org filter is a column equality on
        # each — no joins.
        model_stmt = model_stmt.where(Model.owner_principal_id == owner_principal_id)
        instance_stmt = instance_stmt.where(
            ModelInstance.owner_principal_id == owner_principal_id
        )

    model_count = (await session.exec(model_stmt)).one()
    model_instance_count = (await session.exec(instance_stmt)).one()
    return ResourceCounts(
        cluster_count=cluster_count,
        worker_count=worker_count,
        gpu_count=gpu_count,
        model_count=model_count,
        model_instance_count=model_instance_count,
    )


async def get_system_load(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
) -> SystemLoadSummary:
    _, _, current_system_loads = await _load_dashboard_worker_summary(
        session, cluster_id, owner_principal_id
    )
    current_system_load = next(
        (load for load in current_system_loads if load.cluster_id == cluster_id),
        SystemLoad(
            cluster_id=cluster_id,
            cpu=0,
            ram=0,
            gpu=0,
            vram=0,
        ),
    )

    now = datetime.now(timezone.utc)

    one_hour_ago = int((now - timedelta(hours=1)).timestamp())

    if cluster_id is not None:
        statement = select(SystemLoad).where(
            SystemLoad.timestamp >= one_hour_ago,
            SystemLoad.cluster_id == cluster_id,
        )
    elif owner_principal_id is not None:
        # SystemLoad rows aren't denormalized with owner_principal_id, so
        # narrow via the owning Cluster ids. There's one row per cluster
        # per timestamp, so for org dashboards we average the per-cluster
        # rates by timestamp — otherwise the UI would plot N overlapping
        # series for an org with N clusters.
        #
        # AVG (not SUM) because cpu/ram/gpu/vram are utilization rates
        # (avg per worker / per GPU); summing percentages crosses 100%
        # nonsense. AVG of per-cluster averages loses the worker-count
        # weighting the platform-wide pre-aggregate (cluster_id IS NULL)
        # has, but the historical worker-count isn't on SystemLoad, so
        # a true weighted average isn't available without a separate
        # per-org pre-aggregate. Good-enough first pass.
        cluster_subq = select(Cluster.id).where(
            Cluster.owner_principal_id == owner_principal_id,
            Cluster.deleted_at.is_(None),
        )
        statement = (
            select(
                SystemLoad.timestamp.label("timestamp"),
                func.avg(SystemLoad.cpu).label("cpu"),
                func.avg(SystemLoad.ram).label("ram"),
                func.avg(SystemLoad.gpu).label("gpu"),
                func.avg(SystemLoad.vram).label("vram"),
            )
            .where(
                SystemLoad.timestamp >= one_hour_ago,
                SystemLoad.cluster_id.in_(cluster_subq),
            )
            .group_by(SystemLoad.timestamp)
        )
    else:
        # Platform-wide aggregate dashboard preserves the historical
        # behavior: aggregate-cluster_id rows (cluster_id IS NULL) are
        # the platform-level summary, computed by the collector.
        statement = select(SystemLoad).where(
            SystemLoad.timestamp >= one_hour_ago,
            SystemLoad.cluster_id.is_(None),
        )

    system_loads = (await session.exec(statement)).all()

    cpu = []
    ram = []
    gpu = []
    vram = []
    for system_load in system_loads:
        cpu.append(
            TimeSeriesData(
                timestamp=system_load.timestamp,
                value=system_load.cpu,
            )
        )
        ram.append(
            TimeSeriesData(
                timestamp=system_load.timestamp,
                value=system_load.ram,
            )
        )
        gpu.append(
            TimeSeriesData(
                timestamp=system_load.timestamp,
                value=system_load.gpu,
            )
        )
        vram.append(
            TimeSeriesData(
                timestamp=system_load.timestamp,
                value=system_load.vram,
            )
        )
    cpu.sort(key=lambda x: x.timestamp, reverse=False)
    ram.sort(key=lambda x: x.timestamp, reverse=False)
    gpu.sort(key=lambda x: x.timestamp, reverse=False)
    vram.sort(key=lambda x: x.timestamp, reverse=False)
    return SystemLoadSummary(
        current=CurrentSystemLoad(
            cpu=current_system_load.cpu,
            ram=current_system_load.ram,
            gpu=current_system_load.gpu,
            vram=current_system_load.vram,
        ),
        history=HistorySystemLoad(
            cpu=cpu,
            ram=ram,
            gpu=gpu,
            vram=vram,
        ),
    )


async def get_model_usage_stats(
    session: AsyncSession,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    model_ids: Optional[List[int]] = None,
    user_ids: Optional[List[int]] = None,
    cluster_id: Optional[int] = None,
    provider_model_names: Optional[Dict[int, Optional[List[str]]]] = None,
    owner_principal_id: Optional[int] = None,
) -> ModelUsageStats:
    if start_date is None or end_date is None:
        end_date = date.today()
        start_date = end_date - timedelta(days=31)
    statement = (
        select(
            ModelUsage.date,
            func.sum(ModelUsage.prompt_token_count).label('total_prompt_tokens'),
            func.sum(ModelUsage.completion_token_count).label(
                'total_completion_tokens'
            ),
            func.sum(ModelUsage.request_count).label('total_requests'),
        )
        .where(ModelUsage.date >= start_date)
        .where(ModelUsage.date <= end_date)
        .group_by(ModelUsage.date)
        .order_by(ModelUsage.date)
    )

    or_conditions = []
    if model_ids is not None:
        or_conditions.append(col(ModelUsage.model_id).in_(model_ids))
    for provider_id, model_names in (provider_model_names or {}).items():
        if provider_id is not None:
            and_conds = [col(ModelUsage.provider_id) == provider_id]
            if model_names:
                and_conds.append(col(ModelUsage.model_name).in_(model_names))
            or_conditions.append(and_(*and_conds))
    if or_conditions:
        statement = statement.where(or_(*or_conditions))

    if user_ids is not None:
        statement = statement.where(col(ModelUsage.user_id).in_(user_ids))

    if cluster_id is not None:
        statement = statement.where(
            col(ModelUsage.model_id).in_(
                select(Model.id).where(Model.cluster_id == cluster_id)
            )
        )
    if owner_principal_id is not None:
        statement = statement.where(ModelUsage.owner_principal_id == owner_principal_id)

    results = (await session.exec(statement)).all()

    prompt_token_history = []
    completion_token_history = []
    api_request_history = []
    for result in results:
        prompt_token_history.append(
            TimeSeriesData(
                timestamp=int(
                    datetime.combine(result.date, datetime.min.time()).timestamp()
                ),
                value=result.total_prompt_tokens,
            )
        )
        completion_token_history.append(
            TimeSeriesData(
                timestamp=int(
                    datetime.combine(result.date, datetime.min.time()).timestamp()
                ),
                value=result.total_completion_tokens,
            )
        )
        api_request_history.append(
            TimeSeriesData(
                timestamp=int(
                    datetime.combine(result.date, datetime.min.time()).timestamp()
                ),
                value=result.total_requests,
            )
        )

    return ModelUsageStats(
        api_request_history=api_request_history,
        prompt_token_history=prompt_token_history,
        completion_token_history=completion_token_history,
    )


async def get_model_usage_summary(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
) -> ModelUsageSummary:
    model_usage_stats = await get_model_usage_stats(
        session,
        cluster_id=cluster_id,
        owner_principal_id=owner_principal_id,
    )
    # get top users
    today = date.today()
    one_month_ago = today - timedelta(days=31)

    statement = (
        select(
            ModelUsage.user_id,
            User.name.label('username'),
            func.sum(ModelUsage.prompt_token_count).label('total_prompt_tokens'),
            func.sum(ModelUsage.completion_token_count).label(
                'total_completion_tokens'
            ),
        )
        .join(User, ModelUsage.user_id == User.id)
        .where(ModelUsage.date >= one_month_ago)
        .group_by(ModelUsage.user_id, User.name)
        .order_by(
            func.sum(
                ModelUsage.prompt_token_count + ModelUsage.completion_token_count
            ).desc()
        )
        .limit(10)
    )

    if cluster_id is not None:
        statement = statement.where(
            col(ModelUsage.model_id).in_(
                select(Model.id).where(Model.cluster_id == cluster_id)
            )
        )
    if owner_principal_id is not None:
        statement = statement.where(ModelUsage.owner_principal_id == owner_principal_id)

    results = (await session.exec(statement)).all()
    top_users = []
    for result in results:
        top_users.append(
            ModelUsageUserSummary(
                user_id=result.user_id,
                username=result.username,
                prompt_token_count=result.total_prompt_tokens,
                completion_token_count=result.total_completion_tokens,
            )
        )

    return ModelUsageSummary(
        api_request_history=model_usage_stats.api_request_history,
        prompt_token_history=model_usage_stats.prompt_token_history,
        completion_token_history=model_usage_stats.completion_token_history,
        top_users=top_users,
    )


async def _get_maas_active_models(
    session: AsyncSession,
    owner_principal_id: Optional[int] = None,
) -> List[ModelSummary]:
    if owner_principal_id is None:
        all_providers = await ModelProvider.all_by_fields(
            session, fields={"deleted_at": None}
        )
    else:
        # ``ModelProvider.owner_principal_id IS NULL`` means a global,
        # admin-managed provider that every Org can call. An Org owner
        # viewing their dashboard should see usage of those alongside
        # their own org-scoped providers — otherwise active_models
        # would silently drop traffic the org actually generated.
        stmt = select(ModelProvider).where(
            ModelProvider.deleted_at.is_(None),
            or_(
                ModelProvider.owner_principal_id == owner_principal_id,
                ModelProvider.owner_principal_id.is_(None),
            ),
        )
        all_providers = (await session.exec(stmt)).all()
    if not all_providers:
        return []

    provider_ids = [p.id for p in all_providers]
    models_by_provider_and_name = {
        (p.id, m.name): m for p in all_providers for m in (p.models or [])
    }
    if not models_by_provider_and_name:
        return []

    total_tokens = func.sum(
        ModelUsage.prompt_token_count + ModelUsage.completion_token_count
    )
    # Aggregate model usage in the database for efficiency. Only models still
    # present on their provider are eligible, so a model removed from the
    # provider's list does not show up on the dashboard even though its
    # historical usage rows remain. Filtering in SQL keeps the result bounded
    # by the limit instead of materializing every historical model name.
    current_model_conditions = [
        and_(
            col(ModelUsage.provider_id) == provider_id,
            col(ModelUsage.model_name) == model_name,
        )
        for provider_id, model_name in models_by_provider_and_name
    ]
    statement = (
        select(
            ModelUsage.provider_id,
            ModelUsage.model_name,
            total_tokens.label("total_token_count"),
        )
        .where(col(ModelUsage.provider_id).in_(provider_ids))
        .where(or_(*current_model_conditions))
        .group_by(ModelUsage.provider_id, ModelUsage.model_name)
        .order_by(func.coalesce(total_tokens, 0).desc())
        .limit(10)
    )
    top_model_usages = (await session.exec(statement)).all()

    provider_id_to_name = {p.id: p.name for p in all_providers}

    model_summaries = []
    for usage in top_model_usages:
        model = models_by_provider_and_name.get((usage.provider_id, usage.model_name))

        model_summaries.append(
            ModelSummary(
                provider_id=usage.provider_id,
                provider_name=provider_id_to_name.get(
                    usage.provider_id, "Unknown Provider"
                ),
                name=usage.model_name,
                instance_count=0,
                token_count=int(usage.total_token_count or 0),
                categories=([model.category] if model and model.category else None),
            )
        )

    return model_summaries


async def _get_gpustack_active_models(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
) -> List[ModelSummary]:
    statement = active_model_statement(
        cluster_id=cluster_id, owner_principal_id=owner_principal_id
    )

    results = (await session.exec(statement)).all()

    top_model_ids = [result.id for result in results]
    extra_conditions = [
        col(ModelInstance.model_id).in_(top_model_ids),
    ]
    model_instances: List[ModelInstance] = await ModelInstance.all_by_fields(
        session, fields={}, extra_conditions=extra_conditions
    )
    model_instances_by_id: Dict[int, List[ModelInstance]] = {}
    for model_instance in model_instances:
        if model_instance.model_id not in model_instances_by_id:
            model_instances_by_id[model_instance.model_id] = []
        model_instances_by_id[model_instance.model_id].append(model_instance)

    model_summary = []
    for result in results:
        # We need to summarize the resource claims for all model instances including distributed servers.
        # It's complicated to do this in a SQL statement, so we do it in Python.
        resource_claim = ResourceClaim(
            ram=0,
            vram=0,
        )
        if result.id in model_instances_by_id:
            for model_instance in model_instances_by_id[result.id]:
                aggregate_resource_claim(resource_claim, model_instance)

        model_summary.append(
            ModelSummary(
                id=result.id,
                name=result.name,
                categories=result.categories,
                resource_claim=resource_claim,
                instance_count=result.instance_count,
                token_count=(
                    result.total_token_count
                    if result.total_token_count is not None
                    else 0
                ),
            )
        )

    return model_summary


async def get_active_models(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    owner_principal_id: Optional[int] = None,
) -> List[ModelSummary]:
    summary = await _get_gpustack_active_models(session, cluster_id, owner_principal_id)
    if cluster_id is None:
        maas_active_models = await _get_maas_active_models(session, owner_principal_id)
        summary.extend(maas_active_models)
    summary.sort(key=lambda x: x.token_count, reverse=True)
    summary = summary[:10]
    return summary


def aggregate_resource_claim(
    resource_claim: ResourceClaim,
    model_instance: ModelInstance,
):
    if model_instance.computed_resource_claim is not None:
        resource_claim.ram += model_instance.computed_resource_claim.ram or 0
        for vram in (model_instance.computed_resource_claim.vram or {}).values():
            resource_claim.vram += vram

    if (
        model_instance.distributed_servers
        and model_instance.distributed_servers.subordinate_workers
    ):
        for subworker in model_instance.distributed_servers.subordinate_workers:
            if subworker.computed_resource_claim is not None:
                resource_claim.ram += subworker.computed_resource_claim.ram or 0
                for vram in (subworker.computed_resource_claim.vram or {}).values():
                    resource_claim.vram += vram


def active_model_statement(
    cluster_id: Optional[int],
    owner_principal_id: Optional[int] = None,
) -> select:
    usage_conditions = [Model.id == ModelUsage.model_id]
    if owner_principal_id is not None:
        usage_conditions.append(ModelUsage.owner_principal_id == owner_principal_id)
    usage_sum_query = (
        select(
            Model.id.label('model_id'),
            func.sum(
                ModelUsage.prompt_token_count + ModelUsage.completion_token_count
            ).label('total_token_count'),
        )
        .outerjoin(ModelUsage, and_(*usage_conditions))
        .group_by(Model.id)
    ).alias('usage_sum')

    statement = select(
        Model.id,
        Model.name,
        Model.categories,
        func.count(distinct(ModelInstance.id)).label('instance_count'),
        usage_sum_query.c.total_token_count,
    )
    if cluster_id is not None:
        statement = statement.where(Model.cluster_id == cluster_id)
    if owner_principal_id is not None:
        statement = statement.where(Model.owner_principal_id == owner_principal_id)

    statement = (
        statement.join(ModelInstance, Model.id == ModelInstance.model_id)
        .outerjoin(usage_sum_query, Model.id == usage_sum_query.c.model_id)
        .group_by(
            Model.id,
            usage_sum_query.c.total_token_count,
        )
        .order_by(func.coalesce(usage_sum_query.c.total_token_count, 0).desc())
        .limit(10)
    )

    return statement


async def get_model_usages(
    session: AsyncSession,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    model_ids: Optional[List[int]] = None,
    user_ids: Optional[List[int]] = None,
    provider_model_names: Optional[Dict[int, Optional[List[str]]]] = None,
    owner_principal_id: Optional[int] = None,
) -> List[ModelUsage]:
    if start_date is None or end_date is None:
        end_date = date.today()
        start_date = end_date - timedelta(days=31)

    statement = (
        select(ModelUsage)
        .where(ModelUsage.date >= start_date)
        .where(ModelUsage.date <= end_date)
    )

    or_conditions = []
    if model_ids is not None:
        or_conditions.append(col(ModelUsage.model_id).in_(model_ids))
    for provider_id, model_names in (provider_model_names or {}).items():
        if provider_id is not None:
            and_conds = [col(ModelUsage.provider_id) == provider_id]
            if model_names:
                and_conds.append(col(ModelUsage.model_name).in_(model_names))
            or_conditions.append(and_(*and_conds))
    if or_conditions:
        statement = statement.where(or_(*or_conditions))

    if user_ids is not None:
        statement = statement.where(col(ModelUsage.user_id).in_(user_ids))

    if owner_principal_id is not None:
        statement = statement.where(ModelUsage.owner_principal_id == owner_principal_id)

    statement = statement.order_by(
        desc(ModelUsage.date),
        ModelUsage.user_id,
        ModelUsage.completion_token_count,
    )

    return (await session.exec(statement)).all()


def get_models_by_provider_id(
    provider_model_names: List[str],
) -> Optional[Dict[int, Optional[List[str]]]]:
    model_names_by_provider_id = {}
    for id_prefix_name in provider_model_names or []:
        if ":" not in id_prefix_name:
            continue
        id_str, name = id_prefix_name.split(":", 1)
        try:
            provider_id = int(id_str)
        except ValueError:
            continue
        names: List[str] = model_names_by_provider_id.setdefault(provider_id, [])
        names.extend([name] if name else [])
    return model_names_by_provider_id if len(model_names_by_provider_id) > 0 else None


@router.get("/usage")
async def usage(
    session: SessionDep,
    ctx: TenantContextDep,
    start_date: Optional[date] = Query(
        None,
        description="Start date for the usage data (YYYY-MM-DD). Defaults to 31 days ago.",
    ),
    end_date: Optional[date] = Query(
        None, description="End date for the usage data (YYYY-MM-DD). Defaults to today."
    ),
    model_ids: Optional[List[DatabaseId]] = Query(
        None,
        description="Filter by model IDs. Defaults to all models.",
    ),
    user_ids: Optional[List[DatabaseId]] = Query(
        None, description="Filter by user IDs. Defaults to all users."
    ),
    provider_model_names: Optional[List[str]] = Query(
        None,
        description="Filter by provider and model names. Format is 'provider_id:model_name'. To filter by provider ID only, use 'provider_id:'. Defaults to no filtering.",
    ),
):
    """
    Get model usage records.
    This endpoint returns detailed model usage records within a specified date range.
    """
    owner_principal_id = _resolve_dashboard_scope(ctx)
    items = await get_model_usages(
        session,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
        user_ids=user_ids,
        provider_model_names=get_models_by_provider_id(provider_model_names or []),
        owner_principal_id=owner_principal_id,
    )
    # Cluster attribution belongs to the overview contract; keep the legacy
    # raw-usage payload independent of this storage-only dimension.
    return ItemList[ModelUsage](items=items).model_dump(
        mode='json', exclude={'items': {'__all__': {'cluster_id'}}}
    )


@router.get("/usage/stats")
async def usage_stats(
    session: SessionDep,
    ctx: TenantContextDep,
    start_date: Optional[date] = Query(
        None,
        description="Start date for the usage data (YYYY-MM-DD). Defaults to 31 days ago.",
    ),
    end_date: Optional[date] = Query(
        None, description="End date for the usage data (YYYY-MM-DD). Defaults to today."
    ),
    model_ids: Optional[List[DatabaseId]] = Query(
        None,
        description="Filter by model IDs. Defaults to all models.",
    ),
    user_ids: Optional[List[DatabaseId]] = Query(
        None, description="Filter by user IDs. Defaults to all users."
    ),
    provider_model_names: Optional[List[str]] = Query(
        None,
        description="Filter by provider and model names. Format is 'provider_id:model_name'. To filter by provider ID only, use 'provider_id:'. Defaults to no filtering.",
    ),
):
    """
    Get model usage statistics.
    This endpoint returns aggregated statistics for model usage, including token counts and request counts.
    It can filter by date range, model IDs, user IDs, model names with provider ID prefix.
    """
    owner_principal_id = _resolve_dashboard_scope(ctx)
    return await get_model_usage_stats(
        session,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
        user_ids=user_ids,
        provider_model_names=get_models_by_provider_id(provider_model_names or []),
        owner_principal_id=owner_principal_id,
    )
