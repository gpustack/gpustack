"""Dashboard model activity respects both tenant and cluster boundaries."""

from datetime import date
import operator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
import httpx
import pytest
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.sql import visitors
from sqlalchemy.sql.elements import BinaryExpression
from sqlmodel import col, select

from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import dashboard as route
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.models import Model
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session


def _ctx(owner_id=10, role=OrgRole.OWNER, admin=False, grants=(7,)):
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=admin,
        current_principal_id=owner_id,
        org_role=role,
        accessible_cluster_ids=set(grants),
    )


def _has_predicate(expression, predicate):
    return any(
        isinstance(node, BinaryExpression) and node.compare(predicate)
        for node in visitors.iterate(expression)
    )


def _assert_usage_scope(statement, cluster_id, owner_id):
    if cluster_id is not None:
        assert _has_predicate(
            statement.whereclause,
            col(ModelUsage.model_id).in_(
                select(Model.id).where(Model.cluster_id == cluster_id)
            ),
        )
    else:
        assert 'cluster_id' not in str(statement.whereclause)
    if owner_id is not None:
        assert _has_predicate(
            statement.whereclause, ModelUsage.owner_principal_id == owner_id
        )
    else:
        assert 'owner_principal_id' not in str(statement.whereclause)


@pytest.fixture
def dashboard_data(monkeypatch):
    cluster = SimpleNamespace(id=7, owner_principal_id=20)
    monkeypatch.setattr(route.Cluster, 'one_by_id', AsyncMock(return_value=cluster))
    resources = AsyncMock(
        return_value=dict(
            cluster_count=None,
            worker_count=2,
            gpu_count=4,
            model_count=1,
            model_instance_count=1,
        )
    )
    load = AsyncMock(
        return_value=dict(
            current=dict(cpu=10, ram=20, gpu=30, vram=40),
            history=dict(cpu=[], ram=[], gpu=[], vram=[]),
        )
    )
    monkeypatch.setattr(route, 'get_resource_counts', resources)
    monkeypatch.setattr(route, 'get_system_load', load)
    monkeypatch.setattr(
        route.ModelInstance, 'all_by_fields', AsyncMock(return_value=[])
    )
    monkeypatch.setattr(route, '_get_maas_active_models', AsyncMock(return_value=[]))
    rows = [
        [
            SimpleNamespace(
                date=date.today(),
                total_prompt_tokens=120,
                total_completion_tokens=30,
                total_requests=2,
            )
        ],
        [
            SimpleNamespace(
                user_id=100,
                username='tenant-user',
                total_prompt_tokens=120,
                total_completion_tokens=30,
            )
        ],
        [
            SimpleNamespace(
                id=71,
                name='tenant-model',
                categories=None,
                instance_count=1,
                total_token_count=150,
            )
        ],
    ]
    session = SimpleNamespace(
        exec=AsyncMock(side_effect=[MagicMock(all=lambda r=r: r) for r in rows])
    )
    return SimpleNamespace(
        cluster=cluster, session=session, resources=resources, load=load
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('cluster_id', [None, 7])
@pytest.mark.parametrize(
    'ctx, owner_id',
    [
        (_ctx(), 10),
        (_ctx(owner_id=10, role=None, admin=True), 10),
        (_ctx(owner_id=None, role=None, admin=True), None),
    ],
    ids=['org-owner', 'admin-in-org', 'admin-all'],
)
async def test_dashboard_activity_uses_caller_scope(
    dashboard_data, ctx, owner_id, cluster_id
):
    data = dashboard_data
    result = await route.dashboard(data.session, ctx, cluster_id)

    assert result.model_usage.top_users[0].username == 'tenant-user'
    assert result.model_usage.prompt_token_history[0].value == 120
    assert result.active_models[0].name == 'tenant-model'
    assert result.active_models[0].token_count == 150
    statements = [call.args[0] for call in data.session.exec.await_args_list]
    assert len(statements) == 3
    for statement in statements[:2]:
        _assert_usage_scope(statement, cluster_id, owner_id)
    if owner_id is not None:
        assert _has_predicate(
            statements[2].whereclause, Model.owner_principal_id == owner_id
        )
        assert _has_predicate(statements[2], ModelUsage.owner_principal_id == owner_id)
    if cluster_id is not None:
        assert _has_predicate(statements[2].whereclause, Model.cluster_id == cluster_id)
    infrastructure_owner = owner_id if cluster_id is None else None
    data.resources.assert_awaited_once_with(
        data.session, cluster_id, infrastructure_owner
    )
    data.load.assert_awaited_once_with(data.session, cluster_id, infrastructure_owner)


@pytest.mark.asyncio
@pytest.mark.parametrize('cluster_owner', [None, 10, 20])
@pytest.mark.parametrize(
    'ctx',
    [_ctx(role=OrgRole.MEMBER), _ctx(role=None), _ctx(owner_id=None, role=None)],
    ids=['org-member', 'personal', 'no-tenant'],
)
async def test_cluster_visibility_only_grants_infrastructure(
    dashboard_data, ctx, cluster_owner
):
    data = dashboard_data
    data.cluster.owner_principal_id = cluster_owner
    result = await route.dashboard(data.session, ctx, cluster_id=7)

    assert result.resource_counts.worker_count == 2
    assert result.resource_counts.gpu_count == 4
    assert result.system_load.current.gpu == 30
    assert result.model_usage.model_dump() == dict(
        api_request_history=[],
        completion_token_history=[],
        prompt_token_history=[],
        top_users=[],
    )
    assert result.active_models == []
    data.session.exec.assert_not_awaited()
    data.resources.assert_awaited_once_with(data.session, 7, None)
    data.load.assert_awaited_once_with(data.session, 7, None)


@pytest.mark.asyncio
@pytest.mark.parametrize('role', [None, OrgRole.MEMBER])
async def test_aggregate_dashboard_requires_usage_permission(dashboard_data, role):
    data = dashboard_data
    with pytest.raises(ForbiddenException):
        await route.dashboard(data.session, _ctx(role=role), cluster_id=None)
    data.session.exec.assert_not_awaited()
    data.resources.assert_not_awaited()
    data.load.assert_not_awaited()


@pytest.mark.asyncio
async def test_invisible_cluster_is_rejected_before_reading_activity(dashboard_data):
    data = dashboard_data
    with pytest.raises(NotFoundException):
        await route.dashboard(data.session, _ctx(grants=()), cluster_id=7)
    data.session.exec.assert_not_awaited()
    data.resources.assert_not_awaited()
    data.load.assert_not_awaited()


@pytest.mark.asyncio
async def test_maas_active_models_hide_removed_provider_models(monkeypatch):
    """Only models still present in the provider's current list appear in
    active_models: stale names are filtered out in SQL, and the limit applies
    to the filtered result."""
    provider = SimpleNamespace(
        id=9,
        name='upstream',
        models=[SimpleNamespace(name='kept-model', category='llm')],
    )
    monkeypatch.setattr(
        route.ModelProvider, 'all_by_fields', AsyncMock(return_value=[provider])
    )
    usages = [
        SimpleNamespace(provider_id=9, model_name='kept-model', total_token_count=10)
    ]
    session = SimpleNamespace(
        exec=AsyncMock(return_value=MagicMock(all=lambda: usages))
    )

    result = await route._get_maas_active_models(session)

    assert [summary.name for summary in result] == ['kept-model']
    assert result[0].provider_id == 9
    assert result[0].provider_name == 'upstream'
    assert result[0].categories == ['llm']
    statement = session.exec.await_args.args[0]
    sql = str(
        statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}
        )
    )
    assert 'kept-model' in sql
    assert 'removed-model' not in sql


@pytest.mark.asyncio
async def test_maas_active_models_empty_provider_models_returns_no_rows(monkeypatch):
    """A provider with no models left on its list yields no active models and
    does not query model usage at all."""
    provider = SimpleNamespace(id=9, name='upstream', models=[])
    monkeypatch.setattr(
        route.ModelProvider, 'all_by_fields', AsyncMock(return_value=[provider])
    )
    session = SimpleNamespace(exec=AsyncMock())

    assert await route._get_maas_active_models(session) == []
    session.exec.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('dialect', [postgresql.dialect(), mysql.dialect()])
@pytest.mark.parametrize('model_ids', [None, [], [99]])
async def test_usage_filters_cannot_widen_cluster_scope(dialect, model_ids):
    session = SimpleNamespace(exec=AsyncMock(return_value=MagicMock(all=lambda: [])))
    await route.get_model_usage_stats(
        session,
        cluster_id=7,
        owner_principal_id=10,
        model_ids=model_ids,
        provider_model_names={9: ['provider-model']},
    )
    statement = session.exec.await_args.args[0]
    _assert_usage_scope(statement, 7, 10)
    sql = str(
        statement.compile(dialect=dialect, compile_kwargs={'literal_binds': True})
    )
    assert 'models.cluster_id = 7' in sql
    assert 'model_usages.owner_principal_id = 10' in sql


@pytest.mark.asyncio
async def test_empty_cluster_usage_does_not_fall_back_to_platform_totals():
    session = SimpleNamespace(exec=AsyncMock(return_value=MagicMock(all=lambda: [])))
    result = await route.get_model_usage_summary(session, cluster_id=7)
    assert result.top_users == []
    assert result.prompt_token_history == []
    for call in session.exec.await_args_list:
        _assert_usage_scope(call.args[0], 7, None)


class _FixedDate(date):
    @classmethod
    def today(cls) -> date:
        return date(2026, 12, 15)


def _date_bounds(expression):
    lower = None
    upper = None
    for node in visitors.iterate(expression):
        if (
            isinstance(node, BinaryExpression)
            and getattr(node.left, 'name', None) == 'date'
            and hasattr(node.right, 'value')
        ):
            if node.operator is operator.ge:
                lower = node.right.value
            elif node.operator is operator.le:
                upper = node.right.value
    return lower, upper


@pytest.mark.asyncio
@pytest.mark.parametrize('helper_name', ['get_model_usage_stats', 'get_model_usages'])
@pytest.mark.parametrize(
    'start_date, end_date, expected_start, expected_end',
    [
        (None, None, date(2026, 11, 14), date(2026, 12, 15)),
        (date(2026, 10, 1), None, date(2026, 10, 1), date(2026, 12, 15)),
        (None, date(2026, 10, 15), date(2026, 9, 14), date(2026, 10, 15)),
        (date(2026, 10, 1), date(2026, 10, 15), date(2026, 10, 1), date(2026, 10, 15)),
    ],
    ids=['both-omitted', 'start-only', 'end-only', 'both-provided'],
)
async def test_usage_date_defaults_preserve_supplied_bound(
    monkeypatch,
    helper_name,
    start_date,
    end_date,
    expected_start,
    expected_end,
):
    """Missing start_date or end_date defaults independently without
    overwriting the other bound."""
    monkeypatch.setattr(route, 'date', _FixedDate)
    session = SimpleNamespace(exec=AsyncMock(return_value=MagicMock(all=lambda: [])))
    helper = getattr(route, helper_name)

    await helper(session, start_date=start_date, end_date=end_date)

    statement = session.exec.await_args.args[0]
    assert _date_bounds(statement.whereclause) == (expected_start, expected_end)


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/v2/dashboard/usage', '/v2/dashboard/usage/stats'])
@pytest.mark.parametrize(
    'params, expected_start, expected_end',
    [
        ({}, date(2026, 11, 14), date(2026, 12, 15)),
        ({'start_date': '2026-10-01'}, date(2026, 10, 1), date(2026, 12, 15)),
        ({'end_date': '2026-10-15'}, date(2026, 9, 14), date(2026, 10, 15)),
    ],
    ids=['both-omitted', 'start-only', 'end-only'],
)
async def test_usage_routes_preserve_partial_date_bounds(
    monkeypatch, path, params, expected_start, expected_end
):
    """Dashboard usage endpoints honor a single start_date or end_date
    query parameter."""
    monkeypatch.setattr(route, 'date', _FixedDate)
    session = SimpleNamespace(exec=AsyncMock(return_value=MagicMock(all=lambda: [])))
    app = FastAPI()
    app.include_router(route.router, prefix='/v2/dashboard')
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: _ctx(
        owner_id=None, role=None, admin=True
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.get(path, params=params)

    assert response.status_code == 200
    statement = session.exec.await_args.args[0]
    assert _date_bounds(statement.whereclause) == (expected_start, expected_end)


@pytest.mark.asyncio
async def test_dashboard_single_worker_projection_and_tenant_parity():
    """Dashboard shares one raw Worker projection across resource_counts and
    system_load, preserves provisioning semantics, and enforces org/cluster scope."""
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
    from gpustack.schemas.models import Model, ModelInstance, SourceEnum
    from gpustack.schemas.principals import Principal, PrincipalType
    from gpustack.schemas.workers import (
        CPUInfo,
        GPUCoreInfo,
        GPUDeviceStatus,
        MemoryInfo,
        Worker,
        WorkerStateEnum,
        WorkerStatus,
    )

    def _status(cpu_u: float, ram_u: float, gpu_u: float, vram_u: float, gpus: int):
        return WorkerStatus(
            cpu=CPUInfo(total=16, utilization_rate=cpu_u),
            memory=MemoryInfo(total=100, used=int(ram_u), utilization_rate=ram_u),
            gpu_devices=[
                GPUDeviceStatus(
                    vendor="NVIDIA",
                    type="cuda",
                    index=i,
                    name="H100",
                    core=GPUCoreInfo(total=132, utilization_rate=gpu_u),
                    memory=MemoryInfo(
                        is_unified_memory=False,
                        total=100,
                        used=int(vram_u),
                        utilization_rate=vram_u,
                    ),
                )
                for i in range(gpus)
            ],
        )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            org1 = Principal(name="org-1", kind=PrincipalType.ORG)
            org2 = Principal(name="org-2", kind=PrincipalType.ORG)
            session.add_all([org1, org2])
            await session.commit()
            await session.refresh(org1)
            await session.refresh(org2)

            c1 = Cluster(
                name="c1",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org1.id,
            )
            c2 = Cluster(
                name="c2",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org2.id,
            )
            session.add_all([c1, c2])
            await session.commit()
            await session.refresh(c1)
            await session.refresh(c2)

            session.add_all(
                [
                    Worker(
                        name="w1-ready",
                        hostname="h1",
                        worker_uuid="u-1",
                        ip="10.0.0.1",
                        ifname="eth0",
                        port=10150,
                        cluster_id=c1.id,
                        owner_principal_id=org1.id,
                        state=WorkerStateEnum.READY,
                        status=_status(20.0, 40.0, 60.0, 80.0, gpus=2),
                    ),
                    # Provisioning worker counts toward resources, excluded from load.
                    Worker(
                        name="w1-prov",
                        hostname="h2",
                        worker_uuid="u-2",
                        ip="10.0.0.2",
                        ifname="eth0",
                        port=10150,
                        cluster_id=c1.id,
                        owner_principal_id=org1.id,
                        state=WorkerStateEnum.PROVISIONING,
                        status=_status(100.0, 100.0, 100.0, 100.0, gpus=1),
                    ),
                    Worker(
                        name="w2-ready",
                        hostname="h3",
                        worker_uuid="u-3",
                        ip="10.0.0.3",
                        ifname="eth0",
                        port=10150,
                        cluster_id=c2.id,
                        owner_principal_id=org2.id,
                        state=WorkerStateEnum.READY,
                        status=_status(80.0, 60.0, 20.0, 40.0, gpus=2),
                    ),
                ]
            )
            m1 = Model(
                name="m1",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m1",
                cluster_id=c1.id,
                owner_principal_id=org1.id,
                replicas=1,
            )
            m2 = Model(
                name="m2",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m2",
                cluster_id=c2.id,
                owner_principal_id=org2.id,
                replicas=1,
            )
            session.add_all([m1, m2])
            await session.commit()
            await session.refresh(m1)
            await session.refresh(m2)
            session.add_all(
                [
                    ModelInstance(
                        name="mi1",
                        source=SourceEnum.HUGGING_FACE,
                        model_id=m1.id,
                        model_name=m1.name,
                        cluster_id=c1.id,
                        owner_principal_id=org1.id,
                    ),
                    ModelInstance(
                        name="mi2",
                        source=SourceEnum.HUGGING_FACE,
                        model_id=m2.id,
                        model_name=m2.name,
                        cluster_id=c2.id,
                        owner_principal_id=org2.id,
                    ),
                ]
            )
            await session.commit()

            # Count how many SQL statements touch workers inside one dashboard() call.
            executed_sql = []
            orig_exec = session.exec

            async def tracking_exec(stmt, *args, **kwargs):
                executed_sql.append(str(stmt))
                return await orig_exec(stmt, *args, **kwargs)

            session.exec = tracking_exec

            org1_ctx = _ctx(owner_id=org1.id, role=OrgRole.OWNER, grants=())
            summary = await route.dashboard(session, org1_ctx, cluster_id=None)

            assert summary.resource_counts.cluster_count == 1
            assert summary.resource_counts.worker_count == 2
            assert summary.resource_counts.gpu_count == 3
            assert summary.resource_counts.model_count == 1
            assert summary.resource_counts.model_instance_count == 1
            assert summary.system_load.current.cpu == pytest.approx(20.0)
            assert summary.system_load.current.ram == pytest.approx(40.0)
            assert summary.system_load.current.gpu == pytest.approx(60.0)
            assert summary.system_load.current.vram == pytest.approx(80.0)

            worker_queries = [sql for sql in executed_sql if "FROM workers" in sql]
            assert len(worker_queries) == 1
    finally:
        await engine.dispose()
