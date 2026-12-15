from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ForbiddenException
from gpustack.schemas.clusters import ClusterStateEnum
from gpustack.schemas.dashboard_overview import (
    DashboardApiKey,
    DashboardDeploymentSummary,
    DashboardMetrics,
    DashboardRank,
    DashboardResourceSummary,
)
from gpustack.schemas.models import ModelInstanceStateEnum, ModelStateEnum
from gpustack.schemas.principals import OrgRole
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server import dashboard_overview as service


def context(org=None, admin=True, role=OrgRole.OWNER):
    return SimpleNamespace(
        is_platform_admin=admin,
        current_principal_id=org,
        org_role=role,
        user=SimpleNamespace(id=1, kind=None),
        scoped_cluster_id=None,
        accessible_cluster_ids=[],
    )


@pytest.mark.asyncio
async def test_common_service_does_not_allow_a_pinned_scope_to_be_widened():
    with pytest.raises(ForbiddenException):
        await service.get_overview(None, context(org=7), consumer_id=8)
    with pytest.raises(ForbiddenException):
        await service.get_overview(
            None, context(org=7, admin=False, role=OrgRole.MEMBER)
        )


@pytest.mark.asyncio
async def test_common_statistics_cache_and_aggregate_scope(monkeypatch):
    service._overview_cache.clear()
    monkeypatch.setattr(
        service,
        'datetime',
        SimpleNamespace(
            now=lambda _: datetime(2026, 10, 28, 4, 0, tzinfo=timezone.utc)
        ),
    )
    counts = DashboardMetrics(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        api_requests=5,
        active_users=1,
    )
    monkeypatch.setattr(service.usage, 'begin_snapshot', AsyncMock())
    query_metrics = AsyncMock(return_value=counts)
    monkeypatch.setattr(service.usage, 'query_metrics', query_metrics)
    monkeypatch.setattr(
        service.usage, 'query_lifetime', AsyncMock(return_value=(counts, 0))
    )
    monkeypatch.setattr(service.usage, 'query_buckets', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        service.usage,
        'query_users',
        AsyncMock(return_value=[DashboardRank(id=1, name='User')]),
    )
    monkeypatch.setattr(
        service.usage,
        'query_api_keys',
        AsyncMock(
            return_value=[DashboardApiKey(id=10, name='Prod Key', user_name='User')]
        ),
    )
    monkeypatch.setattr(service.usage, 'query_routes', AsyncMock(return_value=[]))
    monkeypatch.setattr(service.usage, 'query_route_trends', AsyncMock(return_value=[]))
    monkeypatch.setattr(service.usage, 'query_route_count', AsyncMock(return_value=2))
    monkeypatch.setattr(service, 'cluster_options', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        service, 'get_overview_active_models', AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        service,
        'get_resource_summary',
        AsyncMock(return_value=DashboardResourceSummary()),
    )
    try:
        common = await service.get_overview(None, context())
        assert common.current == counts
        assert common.route_count == 2
        assert not any('organization' in key for key in common.model_dump())
        assert not hasattr(common.users_by_tokens[0], 'organizations')
        sql = str(
            query_metrics.await_args_list[0]
            .args[1]
            .select()
            .compile(compile_kwargs={'literal_binds': True})
        )
        assert 'consumer_principal_id =' not in sql
        assert "principals.kind = 'org'" not in sql
        cached = await service.get_overview(None, context())
        assert cached == common
        assert query_metrics.await_count == 3
        await service.get_overview(None, context(), consumer_id=7)
        assert query_metrics.await_count == 6
        sql = str(
            query_metrics.await_args_list[3]
            .args[1]
            .select()
            .compile(compile_kwargs={'literal_binds': True})
        )
        assert 'model_usages.consumer_principal_id = 7' in sql
    finally:
        service._overview_cache.clear()


def test_resource_summary_helpers_apply_strict_unhealthy_rules():
    clusters = [
        SimpleNamespace(id=1, name='prod', state=ClusterStateEnum.READY),
        SimpleNamespace(id=2, name='staging', state=ClusterStateEnum.PROVISIONING),
    ]
    cluster_group = service._summarize_clusters(clusters)
    assert cluster_group.total == 2
    assert cluster_group.unhealthy == 0
    assert cluster_group.states == {'ready': 1, 'provisioning': 1}
    assert [(i.id, i.name, i.state) for i in cluster_group.unhealthy_items] == [
        (2, 'staging', 'provisioning')
    ]

    workers = [
        SimpleNamespace(
            id=1,
            name='w-ready',
            state=WorkerStateEnum.READY,
            status=SimpleNamespace(gpu_devices=[{}, {}]),
        ),
        SimpleNamespace(
            id=2,
            name='w-maint',
            state=WorkerStateEnum.MAINTENANCE,
            status=SimpleNamespace(gpu_devices=[{}]),
        ),
        SimpleNamespace(
            id=3,
            name='w-prov',
            state=WorkerStateEnum.PROVISIONING,
            status=SimpleNamespace(gpu_devices=[{}]),
        ),
        SimpleNamespace(
            id=4,
            name='w-unreach',
            state=WorkerStateEnum.UNREACHABLE,
            status=SimpleNamespace(gpu_devices=[{}, {}]),
        ),
        SimpleNamespace(
            id=5,
            name='w-err',
            state=WorkerStateEnum.ERROR,
            status=SimpleNamespace(gpu_devices=[{}]),
        ),
        SimpleNamespace(
            id=6,
            name='w-not-ready',
            state=WorkerStateEnum.NOT_READY,
            status=None,
        ),
    ]
    worker_group, gpu_group = service._summarize_workers_and_gpus(workers)
    assert worker_group.total == 6
    assert worker_group.unhealthy == 3
    assert [(i.name, i.state) for i in worker_group.unhealthy_items] == [
        ('w-err', 'error'),
        ('w-unreach', 'unreachable'),
        ('w-not-ready', 'not_ready'),
    ]
    assert gpu_group.total == 7
    assert gpu_group.unhealthy == 3
    assert gpu_group.states == {
        'online': 2,
        'maintenance': 1,
        'initializing': 1,
        'offline': 3,
    }

    models = [
        SimpleNamespace(
            id=1,
            name='m-run',
            replicas=2,
            ready_replicas=2,
            state=ModelStateEnum.RUNNING,
        ),
        SimpleNamespace(
            id=2,
            name='m-stop',
            replicas=0,
            ready_replicas=0,
            state=ModelStateEnum.ERROR,
        ),
        SimpleNamespace(
            id=3,
            name='m-pend',
            replicas=1,
            ready_replicas=0,
            state=ModelStateEnum.PENDING,
        ),
        SimpleNamespace(
            id=4,
            name='m-part',
            replicas=2,
            ready_replicas=1,
            state=ModelStateEnum.PARTIAL,
        ),
        SimpleNamespace(
            id=5, name='m-err', replicas=1, ready_replicas=0, state=ModelStateEnum.ERROR
        ),
    ]
    deployment_group = service._summarize_deployments(models)
    assert deployment_group.total == 5
    assert deployment_group.unhealthy == 2
    assert deployment_group.states == {
        'running': 1,
        'stopped': 1,
        'pending': 1,
        'partial': 1,
        'error': 1,
    }
    assert [(i.name, i.state) for i in deployment_group.unhealthy_items] == [
        ('m-err', 'error'),
        ('m-part', 'partial'),
    ]

    instances = [
        SimpleNamespace(id=1, name='r-run', state=ModelInstanceStateEnum.RUNNING),
        SimpleNamespace(id=2, name='r-dl', state=ModelInstanceStateEnum.DOWNLOADING),
        SimpleNamespace(id=3, name='r-start', state=ModelInstanceStateEnum.STARTING),
        SimpleNamespace(
            id=4, name='r-unreach', state=ModelInstanceStateEnum.UNREACHABLE
        ),
        SimpleNamespace(id=5, name='r-err-1', state=ModelInstanceStateEnum.ERROR),
        SimpleNamespace(id=6, name='r-err-2', state=ModelInstanceStateEnum.ERROR),
        SimpleNamespace(id=7, name='r-err-3', state=ModelInstanceStateEnum.ERROR),
        SimpleNamespace(id=8, name='r-err-4', state=ModelInstanceStateEnum.ERROR),
        SimpleNamespace(id=9, name='r-err-5', state=ModelInstanceStateEnum.ERROR),
    ]
    replica_group = service._summarize_replicas(instances)
    assert replica_group.total == 9
    assert replica_group.unhealthy == 6
    assert len(replica_group.unhealthy_items) == 5
    assert all(item.state == 'error' for item in replica_group.unhealthy_items)


@pytest.mark.asyncio
async def test_resource_summary_returns_system_scope_independent_of_usage_filters(
    monkeypatch,
):
    exec_result = SimpleNamespace(
        all=lambda: [
            SimpleNamespace(id=1, name='prod', state=ClusterStateEnum.READY),
        ]
    )
    session = SimpleNamespace(exec=AsyncMock(return_value=exec_result))
    workers_query = AsyncMock(return_value=[])
    models_query = AsyncMock(return_value=[])
    instances_query = AsyncMock(return_value=[])
    monkeypatch.setattr(service.Worker, 'all_by_fields', workers_query)
    monkeypatch.setattr(service.Model, 'all_by_fields', models_query)
    monkeypatch.setattr(service.ModelInstance, 'all_by_fields', instances_query)

    summary = await service.get_resource_summary(session, context(), owner_id=7)
    assert summary.clusters.total == 1
    assert summary.workers.total == 0
    assert summary.gpus.total == 0
    assert workers_query.await_args.kwargs['fields'] == {
        'deleted_at': None,
        'owner_principal_id': 7,
    }
    assert models_query.await_args.kwargs['fields'] == {
        'deleted_at': None,
        'owner_principal_id': 7,
    }
    assert instances_query.await_args.kwargs['fields'] == {
        'deleted_at': None,
        'owner_principal_id': 7,
    }


def test_gpu_utilization_averages_only_ready_workers_with_reported_metrics():
    workers = [
        SimpleNamespace(
            state=WorkerStateEnum.READY,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(
                        core=SimpleNamespace(utilization_rate=40.0),
                        memory=SimpleNamespace(utilization_rate=60.0),
                    ),
                    SimpleNamespace(
                        core=SimpleNamespace(utilization_rate=80.0),
                        memory=SimpleNamespace(utilization_rate=None),
                    ),
                ]
            ),
        ),
        SimpleNamespace(
            state=WorkerStateEnum.READY,
            status=SimpleNamespace(
                gpu_devices=[
                    {
                        'core': {'utilization_rate': 61.0},
                        'memory': {'utilization_rate': 75.0},
                    }
                ]
            ),
        ),
        SimpleNamespace(
            state=WorkerStateEnum.ERROR,
            status=SimpleNamespace(
                gpu_devices=[
                    {
                        'core': {'utilization_rate': 100.0},
                        'memory': {'utilization_rate': 100.0},
                    }
                ]
            ),
        ),
        SimpleNamespace(
            state=WorkerStateEnum.MAINTENANCE,
            status=SimpleNamespace(
                gpu_devices=[
                    {
                        'core': {'utilization_rate': 99.0},
                        'memory': {'utilization_rate': 99.0},
                    }
                ]
            ),
        ),
    ]
    gpu_util, vram_util = service._summarize_gpu_utilization(workers)
    assert gpu_util == 60.3
    assert vram_util == 67.5

    no_metric_workers = [
        SimpleNamespace(
            state=WorkerStateEnum.READY,
            status=SimpleNamespace(gpu_devices=[{'core': {}, 'memory': {}}]),
        ),
        SimpleNamespace(
            state=WorkerStateEnum.UNREACHABLE,
            status=SimpleNamespace(gpu_devices=[{'core': {'utilization_rate': 50.0}}]),
        ),
    ]
    assert service._summarize_gpu_utilization(no_metric_workers) == (None, None)


@pytest.mark.asyncio
async def test_overview_active_models_rank_by_period_and_isolate_recreated_ids(
    monkeypatch,
):
    from gpustack.server.dashboard_usage import DeploymentPeriodUsage

    monkeypatch.setattr(
        service.usage,
        'query_deployment_period_usage',
        AsyncMock(
            return_value=DeploymentPeriodUsage(
                local_tokens={10: 99999, 20: 500, 30: 1200, 40: 0},
                external_tokens={
                    (5, 'gpt-4o'): 800,
                    (5, 'retired-recent'): 150,
                    (5, 'image-gen'): 0,
                },
                local_today_tokens={},
                external_today_tokens={},
                local_requests={10: 10, 20: 5, 30: 8, 40: 2},
                external_requests={
                    (5, 'gpt-4o'): 4,
                    (5, 'retired-recent'): 1,
                    (5, 'image-gen'): 3,
                },
            )
        ),
    )

    local_rows = [
        SimpleNamespace(
            id=20,
            name='qwen3-32b',
            categories=['llm'],
            instance_count=1,
            total_token_count=400,
        ),
        SimpleNamespace(
            id=30,
            name='llama3-8b',
            categories=['llm'],
            instance_count=2,
            total_token_count=3000,
        ),
        SimpleNamespace(
            id=40,
            name='flux-image',
            categories=['image'],
            instance_count=0,
            total_token_count=0,
        ),
    ]
    external_usage_rows = [
        SimpleNamespace(provider_id=5, model_name='gpt-4o', total_token_count=5000),
        SimpleNamespace(
            provider_id=5, model_name='retired-zero', total_token_count=9000
        ),
        SimpleNamespace(
            provider_id=5, model_name='retired-recent', total_token_count=150
        ),
    ]
    session = SimpleNamespace(
        exec=AsyncMock(
            side_effect=[
                SimpleNamespace(all=lambda: local_rows),
                SimpleNamespace(all=lambda: external_usage_rows),
            ]
        )
    )
    provider = SimpleNamespace(
        id=5,
        name='OpenAI',
        models=[SimpleNamespace(name='gpt-4o', category='llm')],
    )
    monkeypatch.setattr(
        service.ModelProvider, 'all_by_fields', AsyncMock(return_value=[provider])
    )
    hydrate = AsyncMock()
    monkeypatch.setattr(service, '_hydrate_local_resource_claims', hydrate)

    items = await service.get_overview_active_models(session, source=None)
    assert isinstance(items[0], DashboardDeploymentSummary)
    assert [(i.name, i.period_token_count, i.token_count) for i in items] == [
        ('llama3-8b', 1200, 3000),
        ('gpt-4o', 800, 5000),
        ('qwen3-32b', 500, 500),
        ('retired-recent', 150, 150),
        ('flux-image', 0, 0),
        ('image-gen', 0, 0),
    ]
    hydrate.assert_awaited_once()


def test_vram_allocation_counts_only_ready_workers_and_includes_subordinates():
    gib = 1024**3
    workers = [
        SimpleNamespace(
            id=1,
            state=WorkerStateEnum.READY,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(memory=SimpleNamespace(total=80 * gib)),
                    SimpleNamespace(memory=SimpleNamespace(total=80 * gib)),
                ]
            ),
        ),
        SimpleNamespace(
            id=2,
            state=WorkerStateEnum.READY,
            status=SimpleNamespace(gpu_devices=[{'memory': {'total': 40 * gib}}]),
        ),
        SimpleNamespace(
            id=3,
            state=WorkerStateEnum.UNREACHABLE,
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(memory=SimpleNamespace(total=80 * gib))]
            ),
        ),
        SimpleNamespace(
            id=4,
            state=WorkerStateEnum.MAINTENANCE,
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(memory=SimpleNamespace(total=80 * gib))]
            ),
        ),
    ]
    instances = [
        SimpleNamespace(
            worker_id=1,
            gpu_indexes=[0, 1],
            gpu_type=None,
            computed_resource_claim=SimpleNamespace(
                ram=0, vram={0: 30 * gib, 1: 30 * gib}
            ),
            distributed_servers=SimpleNamespace(
                subordinate_workers=[
                    SimpleNamespace(
                        worker_id=2,
                        gpu_type=None,
                        computed_resource_claim=SimpleNamespace(
                            ram=0, vram={0: 20 * gib}
                        ),
                    ),
                    SimpleNamespace(
                        worker_id=3,
                        gpu_type=None,
                        computed_resource_claim=SimpleNamespace(
                            ram=0, vram={0: 50 * gib}
                        ),
                    ),
                ]
            ),
        ),
        SimpleNamespace(
            worker_id=3,
            gpu_indexes=[0],
            gpu_type=None,
            computed_resource_claim=SimpleNamespace(ram=0, vram={0: 40 * gib}),
            distributed_servers=None,
        ),
    ]
    allocated, total = service._summarize_vram_allocation(workers, instances)
    assert total == 200 * gib
    assert allocated == 80 * gib

    assert service._summarize_vram_allocation(workers[2:], instances) == (None, None)


@pytest.mark.asyncio
async def test_live_resource_and_active_deployment_queries_exclude_soft_deleted_rows(
    monkeypatch,
):
    recorded = {}

    async def capture_fields(label):
        async def _inner(session, fields=None, **kwargs):
            recorded[label] = dict(fields or {})
            return []

        return _inner

    monkeypatch.setattr(service.Worker, 'all_by_fields', await capture_fields('worker'))
    monkeypatch.setattr(service.Model, 'all_by_fields', await capture_fields('model'))
    monkeypatch.setattr(
        service.ModelInstance, 'all_by_fields', await capture_fields('instance')
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: []))
    )
    await service.get_resource_summary(
        session, context(admin=True, org=None), owner_id=7
    )
    for label in ('worker', 'model', 'instance'):
        assert recorded[label] == {'deleted_at': None, 'owner_principal_id': 7}

    local_exec = AsyncMock(return_value=SimpleNamespace(all=lambda: []))
    await service._list_local_active_models(
        SimpleNamespace(exec=local_exec), local_period_tokens={}
    )
    local_sql = str(
        local_exec.call_args.args[0].compile(compile_kwargs={'literal_binds': True})
    )
    assert 'models.deleted_at IS NULL' in local_sql
    assert 'model_instances.deleted_at IS NULL' in local_sql

    recorded.clear()
    await service._hydrate_local_resource_claims(
        session,
        [DashboardDeploymentSummary(id=1, name='m', instance_count=1, token_count=0)],
    )
    assert recorded['instance'] == {'deleted_at': None}


@pytest.mark.asyncio
async def test_resource_summary_shared_cluster_vram_includes_other_orgs_instances(
    monkeypatch,
):
    gib = 1024**3
    worker = SimpleNamespace(
        id=1,
        cluster_id=100,
        name='shared-w1',
        state=WorkerStateEnum.READY,
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(memory=SimpleNamespace(total=80 * gib))]
        ),
    )
    own_instance = SimpleNamespace(
        id=10,
        model_id=1,
        name='own-inst',
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        gpu_type=None,
        computed_resource_claim=SimpleNamespace(ram=0, vram={0: 20 * gib}),
        distributed_servers=None,
    )
    other_org_instance = SimpleNamespace(
        id=20,
        model_id=2,
        name='other-org-inst',
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        gpu_type=None,
        computed_resource_claim=SimpleNamespace(ram=0, vram={0: 30 * gib}),
        distributed_servers=None,
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: []))
    )
    monkeypatch.setattr(
        service.Worker, 'all_by_fields', AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(service.Model, 'all_by_fields', AsyncMock(return_value=[]))
    instances_mock = AsyncMock(
        side_effect=[[own_instance], [own_instance, other_org_instance]]
    )
    monkeypatch.setattr(service.ModelInstance, 'all_by_fields', instances_mock)

    summary = await service.get_resource_summary(session, context(org=7), owner_id=7)
    # Replicas stay Org-scoped; VRAM includes all live instances on READY workers.
    assert summary.replicas.total == 1
    assert summary.vram_allocated == 50 * gib
    assert summary.vram_total == 80 * gib
    assert instances_mock.await_count == 2
    assert instances_mock.await_args_list[0].kwargs['fields'] == {
        'deleted_at': None,
        'owner_principal_id': 7,
    }
    assert instances_mock.await_args_list[1].kwargs['fields'] == {'deleted_at': None}
    extra_sql = str(
        instances_mock.await_args_list[1]
        .kwargs['extra_conditions'][0]
        .compile(compile_kwargs={'literal_binds': True})
    )
    assert 'model_instances.cluster_id IN (100)' in extra_sql
    assert 'distributed_servers' not in extra_sql


@pytest.mark.asyncio
async def test_local_active_models_keep_scaled_to_zero_with_period_usage_and_honor_cutoff():
    local_rows = [
        SimpleNamespace(
            id=1,
            name='scaled-zero-active',
            categories=['llm'],
            instance_count=0,
            total_token_count=1000,
        ),
        SimpleNamespace(
            id=2,
            name='scaled-zero-idle',
            categories=['llm'],
            instance_count=0,
            total_token_count=5000,
        ),
        SimpleNamespace(
            id=3,
            name='running-no-period',
            categories=['llm'],
            instance_count=1,
            total_token_count=200,
        ),
    ]
    exec_mock = AsyncMock(return_value=SimpleNamespace(all=lambda: local_rows))
    before = datetime(2026, 10, 28).date()
    summaries = await service._list_local_active_models(
        SimpleNamespace(exec=exec_mock),
        local_period_tokens={1: 400},
        before_date=before,
        local_today_tokens={1: 150, 3: 50},
    )
    assert [
        (s.name, s.instance_count, s.period_token_count, s.token_count)
        for s in summaries
    ] == [
        ('scaled-zero-active', 0, 400, 1150),
        ('running-no-period', 1, 0, 250),
    ]
    sql = str(
        exec_mock.call_args.args[0].compile(compile_kwargs={'literal_binds': True})
    )
    assert 'LEFT OUTER JOIN model_instances' in sql
    assert "model_usages.date < '2026-10-28'" in sql


@pytest.mark.asyncio
async def test_validate_cluster_rejects_soft_deleted_cluster(monkeypatch):
    from gpustack.api.exceptions import NotFoundException

    deleted_cluster = SimpleNamespace(
        id=9, deleted_at=datetime(2026, 10, 20, tzinfo=timezone.utc)
    )
    monkeypatch.setattr(
        service.Cluster, 'one_by_id', AsyncMock(return_value=deleted_cluster)
    )
    with pytest.raises(NotFoundException):
        await service.validate_cluster(None, context(admin=True), cluster_id=9)


@pytest.mark.asyncio
async def test_overview_reuses_last_bucket_for_today_and_skips_snapshot_on_cache_hit(
    monkeypatch,
):
    from gpustack.schemas.dashboard_overview import DashboardBucket

    service._overview_cache.clear()
    now = datetime(2026, 10, 28, 4, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(service, 'datetime', SimpleNamespace(now=lambda _: now))
    today_counts = DashboardMetrics(
        input_tokens=40,
        input_cached_tokens=10,
        output_tokens=5,
        total_tokens=45,
        api_requests=2,
        active_users=1,
    )
    bucket = DashboardBucket(
        start=now,
        end=now,
        **today_counts.model_dump(),
    )
    begin_snapshot = AsyncMock()
    query_metrics = AsyncMock(return_value=today_counts)
    monkeypatch.setattr(service.usage, 'begin_snapshot', begin_snapshot)
    monkeypatch.setattr(service.usage, 'query_metrics', query_metrics)
    monkeypatch.setattr(
        service.usage, 'query_buckets', AsyncMock(return_value=[bucket])
    )
    monkeypatch.setattr(
        service.usage, 'query_lifetime', AsyncMock(return_value=(today_counts, 0))
    )
    monkeypatch.setattr(service.usage, 'query_users', AsyncMock(return_value=[]))
    monkeypatch.setattr(service.usage, 'query_api_keys', AsyncMock(return_value=[]))
    monkeypatch.setattr(service.usage, 'query_routes', AsyncMock(return_value=[]))
    monkeypatch.setattr(service.usage, 'query_route_trends', AsyncMock(return_value=[]))
    monkeypatch.setattr(service.usage, 'query_route_count', AsyncMock(return_value=0))
    monkeypatch.setattr(service, 'cluster_options', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        service, 'get_overview_active_models', AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        service,
        'get_resource_summary',
        AsyncMock(return_value=DashboardResourceSummary()),
    )
    try:
        res = await service.get_overview(None, context(), period='7d')
        assert res.today == today_counts
        # 7d derives today from buckets[-1], calling query_metrics only for current & previous.
        assert query_metrics.await_count == 2
        assert begin_snapshot.await_count == 1

        # Cache hit with cluster_id=None skips begin_snapshot completely.
        cached = await service.get_overview(None, context(), period='7d')
        assert cached == res
        assert begin_snapshot.await_count == 1
        assert query_metrics.await_count == 2
    finally:
        service._overview_cache.clear()


def test_deployments_distinguish_pd_startup_partial_from_failed_partial():
    models = [
        SimpleNamespace(
            id=1,
            name='pd-starting',
            replicas=1,
            ready_replicas=2,
            state=ModelStateEnum.PARTIAL,
            degradations=None,
        ),
        SimpleNamespace(
            id=2,
            name='pd-failed-router',
            replicas=1,
            ready_replicas=2,
            state=ModelStateEnum.PARTIAL,
            degradations=None,
        ),
        SimpleNamespace(
            id=3,
            name='pd-degraded',
            replicas=1,
            ready_replicas=2,
            state=ModelStateEnum.PARTIAL,
            degradations=['ratio_unmet'],
        ),
    ]
    instances = [
        SimpleNamespace(id=10, model_id=1, state=ModelInstanceStateEnum.RUNNING),
        SimpleNamespace(id=11, model_id=1, state=ModelInstanceStateEnum.RUNNING),
        SimpleNamespace(id=20, model_id=2, state=ModelInstanceStateEnum.RUNNING),
        SimpleNamespace(id=21, model_id=2, state=ModelInstanceStateEnum.ERROR),
        SimpleNamespace(id=30, model_id=3, state=ModelInstanceStateEnum.RUNNING),
    ]
    group = service._summarize_deployments(models, instances)
    assert group.total == 3
    assert group.states == {'partial': 3}
    assert group.unhealthy == 2
    assert [item.name for item in group.unhealthy_items] == [
        'pd-degraded',
        'pd-failed-router',
    ]
