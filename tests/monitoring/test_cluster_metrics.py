"""Unit tests for cluster-level aggregated hardware monitoring."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.monitoring import clusters as cluster_monitoring
from gpustack.schemas.workers import WorkerStateEnum


def _worker(
    worker_id: int, *, owner: int = 1, gpus: int = 1, state=WorkerStateEnum.READY
):
    return SimpleNamespace(
        id=worker_id,
        name=f'worker-{worker_id}',
        worker_uuid=f'uuid-{worker_id}',
        owner_principal_id=owner,
        deleted_at=None,
        state=state,
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(index=i) for i in range(gpus)]
        ),
    )


@pytest.mark.asyncio
async def test_collect_cluster_metrics_returns_avg_max_and_sums(monkeypatch):
    cluster = SimpleNamespace(id=7, name='prod-a')
    workers = [_worker(1, gpus=2), _worker(2, gpus=2)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    range_calls = []

    async def fake_range(client, url, query, start, end, step):
        range_calls.append(query)
        t0, t1 = end - 60, end
        if query.startswith('avg(') and 'worker_gpu_utilization_percent' in query:
            return [{'metric': {}, 'values': [[t0, '40'], [t1, '50']]}]
        if query.startswith('max(') and 'worker_gpu_utilization_percent' in query:
            return [{'metric': {}, 'values': [[t0, '85'], [t1, '95']]}]
        if query.startswith('avg(') and 'worker_gpu_memory_used_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '60']]}]
        if query.startswith('max(') and 'worker_gpu_memory_used_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '92']]}]
        if query.startswith('sum(') and 'worker_gpu_memory_used_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '1000']]}]
        if query.startswith('sum(') and 'worker_gpu_memory_total_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '2000']]}]
        if query.startswith('avg(') and 'worker_host_cpu_utilization_percent' in query:
            return [{'metric': {}, 'values': [[t1, '25']]}]
        if query.startswith('max(') and 'worker_host_cpu_utilization_percent' in query:
            return [{'metric': {}, 'values': [[t1, '70']]}]
        if query.startswith('avg(') and 'worker_host_memory_used_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '55']]}]
        if query.startswith('max(') and 'worker_host_memory_used_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '80']]}]
        if query.startswith('sum(') and 'worker_host_memory_used_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '4000']]}]
        if query.startswith('sum(') and 'worker_host_memory_total_bytes' in query:
            return [{'metric': {}, 'values': [[t1, '8000']]}]
        return []

    async def fail_instant(*args, **kwargs):
        raise AssertionError('query_instant should not be called for cluster metrics')

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query, 'query_instant', fail_instant
    )

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    assert len(range_calls) == 12
    assert any(
        'clamp_max(' in q and 'worker_gpu_memory_used_bytes' in q for q in range_calls
    )
    assert any(
        'clamp_max(' in q and 'worker_host_memory_used_bytes' in q for q in range_calls
    )
    assert result.cluster_id == 7
    assert result.available is True
    assert result.worker_count == 2
    assert result.ready_worker_count == 2
    assert result.gpu_count == 4

    gpu = result.metrics['gpu_utilization']
    assert gpu.status == 'available'
    assert gpu.supported_statistics == ['avg', 'max']
    assert [(s.statistic, [v for _, v in s.points]) for s in gpu.series] == [
        ('avg', [40.0, 50.0]),
        ('max', [85.0, 95.0]),
    ]
    assert [(s.statistic, s.value) for s in gpu.summaries] == [
        ('avg', 50.0),
        ('max', 95.0),
    ]

    assert result.metrics['vram_utilization'].summaries[1].value == 92.0
    assert result.metrics['gpu_memory_used'].summaries[0].value == 1000.0
    assert result.metrics['gpu_memory_total'].summaries[0].value == 2000.0
    assert result.metrics['host_cpu'].summaries[0].value == 25.0
    assert result.metrics['host_cpu'].summaries[1].value == 70.0
    assert result.metrics['host_memory_utilization'].summaries[1].value == 80.0
    assert result.metrics['host_memory_used'].summaries[0].value == 4000.0
    assert result.metrics['host_memory_total'].summaries[0].value == 8000.0


@pytest.mark.asyncio
async def test_collect_cluster_metrics_handles_prometheus_unavailable(monkeypatch):
    cluster = SimpleNamespace(id=3, name='offline-prom')
    workers = [_worker(1, gpus=1)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query, 'prometheus_url', lambda: None
    )

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    assert result.available is False
    assert result.reason == 'prometheus_unavailable'
    assert result.metrics['gpu_utilization'].status == 'query_error'
    assert result.metrics['gpu_utilization'].reason == 'prometheus_unavailable'
    assert result.metrics['host_cpu'].reason == 'prometheus_unavailable'


@pytest.mark.asyncio
async def test_collect_cluster_metrics_marks_gpu_not_applicable_on_cpu_only(
    monkeypatch,
):
    cluster = SimpleNamespace(id=4, name='cpu-only')
    workers = [_worker(1, gpus=0)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    async def fake_range(client, url, query, start, end, step):
        assert 'worker_gpu_' not in query
        if 'worker_host_cpu' in query:
            return [{'metric': {}, 'values': [[end, '35']]}]
        return [{'metric': {}, 'values': [[end, '50']]}]

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    assert result.available is True
    assert result.gpu_count == 0
    assert result.metrics['gpu_utilization'].status == 'not_applicable'
    assert result.metrics['vram_utilization'].status == 'not_applicable'
    assert result.metrics['gpu_memory_used'].status == 'not_applicable'
    assert result.metrics['host_cpu'].status == 'available'


@pytest.mark.asyncio
async def test_collect_cluster_metrics_multi_chunk_combines_exact_weighted_avg(
    monkeypatch,
):
    cluster = SimpleNamespace(id=9, name='large')
    workers = [_worker(1, gpus=1), _worker(2, gpus=1), _worker(3, gpus=1)]
    monkeypatch.setattr(cluster_monitoring, '_WORKER_CHUNK_SIZE', 2)
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    async def fake_range(client, url, query, start, end, step):
        is_first_chunk = 'worker_id=~"1|2"' in query
        if 'worker_gpu_utilization_percent' in query:
            if query.startswith('sum('):
                return [
                    {'metric': {}, 'values': [[end, '100' if is_first_chunk else '90']]}
                ]
            if query.startswith('count('):
                return [
                    {'metric': {}, 'values': [[end, '2' if is_first_chunk else '1']]}
                ]
            if query.startswith('max('):
                return [
                    {'metric': {}, 'values': [[end, '60' if is_first_chunk else '90']]}
                ]
        return []

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    gpu = result.metrics['gpu_utilization']
    # (100 + 90) / (2 + 1) = 63.333..., max = 90
    assert pytest.approx(gpu.summaries[0].value, rel=1e-4) == 190.0 / 3.0
    assert gpu.summaries[1].value == 90.0


@pytest.mark.asyncio
async def test_collect_cluster_metrics_marks_old_range_samples_as_stale(monkeypatch):
    cluster = SimpleNamespace(id=11, name='stale-cluster')
    workers = [_worker(1, gpus=1)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    async def fake_range(client, url, query, start, end, step):
        # Last sample was 30 minutes before end -> stale.
        return [{'metric': {}, 'values': [[end - 1800, '42']]}]

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    gpu = result.metrics['gpu_utilization']
    assert gpu.status == 'stale'
    assert gpu.reason == 'no_recent_samples'
    assert gpu.summaries[0].value is None
    assert len(gpu.series[0].points) == 1


@pytest.mark.asyncio
async def test_collect_cluster_metrics_7d_window_enforces_hardware_freshness(
    monkeypatch,
):
    cluster = SimpleNamespace(id=12, name='7d-stale')
    workers = [_worker(1, gpus=1)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    async def fake_range(client, url, query, start, end, step):
        # On a 7d window (step=2520s), a point one step before end (42 min old)
        # exceeds the configured hardware freshness limit and must be stale.
        return [{'metric': {}, 'values': [[end - step, '55']]}]

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=7 * 24 * 3600, client=AsyncMock()
    )

    gpu = result.metrics['gpu_utilization']
    assert gpu.status == 'stale'
    assert gpu.reason == 'no_recent_samples'
    assert gpu.summaries[0].value is None


@pytest.mark.asyncio
async def test_collect_cluster_metrics_preserves_completed_metrics_on_timeout(
    monkeypatch,
):
    import asyncio

    cluster = SimpleNamespace(id=13, name='partial-timeout')
    workers = [_worker(1, gpus=1)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )
    monkeypatch.setattr(cluster_monitoring, '_COLLECTION_TIMEOUT_SECONDS', 0.05)

    async def fake_range(client, url, query, start, end, step):
        if 'worker_gpu_utilization_percent' in query:
            return [{'metric': {}, 'values': [[end, '45']]}]
        await asyncio.sleep(0.5)
        return []

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    assert result.available is True
    assert result.metrics['gpu_utilization'].status == 'available'
    assert result.metrics['gpu_utilization'].summaries[0].value == 45.0
    assert result.metrics['host_cpu'].status == 'query_error'


@pytest.mark.asyncio
async def test_collect_cluster_metrics_omits_partial_current_when_chunk_instant_fails(
    monkeypatch,
):
    cluster = SimpleNamespace(id=14, name='multi-chunk-partial-instant')
    workers = [_worker(1, gpus=1), _worker(2, gpus=1), _worker(3, gpus=1)]
    monkeypatch.setattr(cluster_monitoring, '_WORKER_CHUNK_SIZE', 2)
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    # Unaligned custom range (>24h with non-multiple duration so endpoint instant query runs).
    end_ts = 1_700_500_000.0
    start_ts = end_ts - (6 * 86400 + 1000)

    async def fake_range(client, url, query, start, end, step):
        is_first_chunk = 'worker_id=~"1|2"' in query
        if 'worker_gpu_memory_used_bytes' in query and query.startswith('sum('):
            return [
                {'metric': {}, 'values': [[start, '100' if is_first_chunk else '200']]}
            ]
        return []

    async def fake_instant(client, url, query, at):
        if 'worker_id=~"1|2"' in query:
            return [{'metric': {}, 'value': [at, '100']}]
        raise RuntimeError('chunk 2 instant failed')

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query, 'query_instant', fake_instant
    )

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster,
        workers,
        window_seconds=int(end_ts - start_ts),
        start=start_ts,
        end=end_ts,
        client=AsyncMock(),
    )

    vram_used = result.metrics['gpu_memory_used']
    # Range history (100 + 200 = 300) is preserved, while partial current total
    # (100) is NOT reported.
    assert vram_used.series[0].points == [(start_ts, 300.0)]
    assert vram_used.summaries[0].value is None
    assert vram_used.status == 'stale'
    assert vram_used.reason == 'query_failed'


@pytest.mark.asyncio
async def test_collect_cluster_metrics_requires_final_slot_on_aligned_range(
    monkeypatch,
):
    cluster = SimpleNamespace(id=15, name='aligned-stale-tail')
    workers = [_worker(1, gpus=1)]
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query,
        'prometheus_url',
        lambda: 'http://prom.local',
    )

    async def fake_range(client, url, query, start, end, step):
        # Last scrape was at end - 180s: PromQL freshness (120s) still admits
        # the evaluation slot at end - 60s, but leaves the final slot (end) empty.
        return [{'metric': {}, 'values': [[end - 60, '55']]}]

    async def fail_instant(*args, **kwargs):
        raise AssertionError('query_instant should not run on an aligned 1h grid')

    monkeypatch.setattr(cluster_monitoring.prometheus_query, 'query_range', fake_range)
    monkeypatch.setattr(
        cluster_monitoring.prometheus_query, 'query_instant', fail_instant
    )

    result = await cluster_monitoring.collect_cluster_metrics(
        cluster, workers, window_seconds=3600, client=AsyncMock()
    )

    for key in ('gpu_utilization', 'gpu_memory_used', 'host_cpu', 'host_memory_used'):
        metric = result.metrics[key]
        assert metric.status == 'stale'
        assert metric.reason == 'no_recent_samples'
        assert all(summary.value is None for summary in metric.summaries)
        assert len(metric.series[0].points) == 1


def _tenant_ctx(
    *,
    kind=None,
    admin: bool = False,
    principal_id=17,
    accessible_cluster_ids=None,
):
    from gpustack.api.tenant import TenantContext
    from gpustack.schemas.principals import OrgRole, PrincipalType

    return TenantContext(
        user=SimpleNamespace(kind=kind or PrincipalType.USER, id=1),
        is_platform_admin=admin,
        current_principal_id=None if admin else principal_id,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids=set(accessible_cluster_ids or ()),
    )


def _request():
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))


@pytest.mark.asyncio
async def test_cluster_monitoring_rejects_non_user_principal(monkeypatch):
    from gpustack.api.exceptions import ForbiddenException
    from gpustack.routes import resource_monitoring as routes
    from gpustack.schemas.principals import PrincipalType

    lookup = AsyncMock()
    monkeypatch.setattr(routes.Cluster, 'one_by_id', lookup)
    ctx = _tenant_ctx(kind=PrincipalType.SYSTEM)
    with pytest.raises(ForbiddenException):
        await routes.get_cluster_metrics(_request(), SimpleNamespace(), ctx, 1)
    lookup.assert_not_called()


@pytest.mark.asyncio
async def test_cluster_monitoring_rejects_missing_tenant(monkeypatch):
    from gpustack.api.exceptions import ForbiddenException
    from gpustack.routes import resource_monitoring as routes

    lookup = AsyncMock()
    monkeypatch.setattr(routes.Cluster, 'one_by_id', lookup)
    ctx = _tenant_ctx(admin=False, principal_id=None)
    with pytest.raises(ForbiddenException):
        await routes.get_cluster_capabilities(_request(), SimpleNamespace(), ctx, 1)
    lookup.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('cluster_id', [-1, 0, True, False, 2**63])
async def test_cluster_monitoring_rejects_invalid_and_bool_ids(monkeypatch, cluster_id):
    from gpustack.api.exceptions import InvalidException
    from gpustack.routes import resource_monitoring as routes

    lookup = AsyncMock()
    monkeypatch.setattr(routes.Cluster, 'one_by_id', lookup)
    with pytest.raises(InvalidException):
        await routes.get_cluster_metrics(
            _request(), SimpleNamespace(), _tenant_ctx(), cluster_id
        )
    lookup.assert_not_called()


@pytest.mark.asyncio
async def test_cluster_monitoring_hides_foreign_and_soft_deleted_clusters(monkeypatch):
    from datetime import datetime, timezone
    from gpustack.api.exceptions import NotFoundException
    from gpustack.routes import resource_monitoring as routes

    collect = AsyncMock()
    monkeypatch.setattr(routes, 'collect_cluster_metrics', collect)

    # Foreign cluster without cluster_access grant -> 404.
    foreign = SimpleNamespace(
        id=42, name='private', owner_principal_id=99, deleted_at=None
    )
    monkeypatch.setattr(routes.Cluster, 'one_by_id', AsyncMock(return_value=foreign))
    with pytest.raises(NotFoundException):
        await routes.get_cluster_metrics(
            _request(), SimpleNamespace(), _tenant_ctx(), 42
        )

    # Soft-deleted owned cluster -> 404.
    deleted = SimpleNamespace(
        id=43,
        name='deleted',
        owner_principal_id=17,
        deleted_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr(routes.Cluster, 'one_by_id', AsyncMock(return_value=deleted))
    with pytest.raises(NotFoundException):
        await routes.get_cluster_metrics(
            _request(), SimpleNamespace(), _tenant_ctx(), 43
        )
    collect.assert_not_called()


@pytest.mark.asyncio
async def test_cluster_monitoring_allows_cluster_access_grantee(monkeypatch):
    from gpustack.routes import resource_monitoring as routes

    shared_cluster = SimpleNamespace(
        id=55, name='shared-prod', owner_principal_id=99, deleted_at=None
    )
    monkeypatch.setattr(
        routes.Cluster, 'one_by_id', AsyncMock(return_value=shared_cluster)
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: []))
    )
    collect = AsyncMock(return_value=SimpleNamespace(cluster_id=55))
    monkeypatch.setattr(routes, 'collect_cluster_metrics', collect)
    monkeypatch.setattr(
        routes,
        'collect_storage_policy',
        AsyncMock(
            return_value={
                'max_query_seconds': 604800,
                'retention_seconds': None,
                'retention_size': None,
            }
        ),
    )

    grantee_ctx = _tenant_ctx(principal_id=17, accessible_cluster_ids={55})
    metrics_resp = await routes.get_cluster_metrics(
        _request(), session, grantee_ctx, 55
    )
    assert metrics_resp.cluster_id == 55
    collect.assert_awaited_once()

    caps = await routes.get_cluster_capabilities(_request(), session, grantee_ctx, 55)
    assert caps.min_query_seconds == 1
    assert caps.max_query_seconds == 604800


@pytest.mark.asyncio
async def test_cluster_monitoring_dashboard_redirect_parameters(monkeypatch):
    from urllib.parse import parse_qs, urlparse
    from gpustack.api.exceptions import InvalidException
    from gpustack.routes import resource_monitoring as routes

    cluster = SimpleNamespace(
        id=60, name='gpu-east', owner_principal_id=17, deleted_at=None
    )
    monkeypatch.setattr(routes.Cluster, 'one_by_id', AsyncMock(return_value=cluster))
    monkeypatch.setattr(
        routes,
        'get_global_config',
        lambda: SimpleNamespace(
            get_grafana_url=lambda: 'https://grafana.example',
            grafana_worker_dashboard_uid='gpustack-worker',
        ),
    )
    monkeypatch.setattr(
        routes, 'resolve_grafana_base_url', lambda *args: 'https://grafana.example'
    )

    resp = await routes.get_cluster_monitoring_dashboard(
        _request(),
        SimpleNamespace(),
        _tenant_ctx(),
        60,
        start=1730000000,
        end=1730003600,
    )
    assert resp.status_code == 302
    parsed = urlparse(resp.headers['location'])
    assert parsed.path == '/d/gpustack-worker/gpustack-worker'
    query = parse_qs(parsed.query)
    assert query['var-cluster_name'] == ['gpu-east']
    assert query['from'] == ['1730000000000']
    assert query['to'] == ['1730003600000']

    # Unconfigured Grafana -> 422 InvalidException.
    monkeypatch.setattr(
        routes,
        'get_global_config',
        lambda: SimpleNamespace(
            get_grafana_url=lambda: None,
            grafana_worker_dashboard_uid=None,
        ),
    )
    with pytest.raises(InvalidException):
        await routes.get_cluster_monitoring_dashboard(
            _request(), SimpleNamespace(), _tenant_ctx(), 60
        )
