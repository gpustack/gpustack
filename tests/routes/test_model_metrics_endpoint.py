"""Monitoring follows Model authorization and never accepts arbitrary populations."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

from gpustack.api.auth import get_current_user
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import models as route
from gpustack.routes.routes import SYSTEM_ROUTES
from gpustack.schemas.model_metrics import (
    ModelMetrics,
    ModelResourceMetrics,
    ModelMonitoringCapabilities,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session


@pytest.fixture
def monitoring_api(management_app, monkeypatch):
    user = SimpleNamespace(
        id=7,
        name='reader',
        kind=PrincipalType.USER,
        is_admin=False,
        worker=None,
        cluster=None,
    )
    context = TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=42,
        org_role=OrgRole.OWNER,
    )
    instance = SimpleNamespace(
        id=12,
        model_id=9,
        name='instance',
        role=None,
        owner_principal_id=42,
        deleted_at=None,
    )
    model = SimpleNamespace(
        id=9,
        name='model',
        backend='vLLM',
        roles=[],
        disaggregation=None,
        owner_principal_id=42,
        cluster_id=1,
        instances=[instance],
        deleted_at=None,
    )
    runtime = AsyncMock(
        return_value=ModelMetrics(
            model_id=9,
            start=100,
            end=200,
            step=15,
            rate_window_seconds=75,
            last_refreshed_at=200,
            history_scope='current_instances_with_observed_source_history',
        )
    )
    hardware = AsyncMock(
        return_value=ModelResourceMetrics(
            model_id=9,
            start=100,
            end=200,
            step=15,
            last_refreshed_at=200,
            history_scope='owner_qualified_current_associated_resources',
        )
    )
    monkeypatch.setattr(route.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(route, 'collect_model_metrics', runtime, raising=False)
    monkeypatch.setattr(
        route, 'collect_model_resource_metrics', hardware, raising=False
    )
    app = management_app
    monkeypatch.setattr(app, 'dependency_overrides', {})
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_tenant_context] = lambda: context
    app.dependency_overrides[get_session] = lambda: None
    return SimpleNamespace(
        app=app,
        ctx=context,
        user=user,
        model=model,
        instance=instance,
        runtime=runtime,
        hardware=hardware,
    )


def test_scoped_sglang_metrics_use_engine_queries_and_decode_ttft(
    monitoring_api, monkeypatch
):
    from gpustack.monitoring import models as metrics
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import DisaggregationSpec, RoleSpec

    api = monitoring_api
    api.model.backend = "nightly-custom"
    api.model.roles = [RoleSpec(name=role) for role in ("prefill", "decode", "router")]
    api.model.disaggregation = DisaggregationSpec(mode="sglang-nixl")
    api.instance.role = "decode"
    monkeypatch.setattr(route, "collect_model_metrics", metrics.collect_model_metrics)
    monkeypatch.setattr(metrics, "_prometheus_url", lambda: None)
    monkeypatch.setattr(
        InferenceBackend,
        "cached_all",
        AsyncMock(
            return_value=[
                InferenceBackend(
                    backend_name=api.model.backend,
                    owner_principal_id=42,
                    backend_family="SGLang",
                ),
                InferenceBackend(
                    backend_name=api.model.backend,
                    owner_principal_id=43,
                    backend_family="vLLM",
                ),
            ]
        ),
    )
    with TestClient(api.app) as client:
        response = client.get("/v2/models/9/metrics")
    assert response.status_code == 200, response.text
    data = response.json()["metrics"]
    assert data["pd_kv_transfer"]["measurement_scope"] == "bootstrap_handshake"
    assert data["pd_decode_transfer_queue"]["status"] != "unsupported"
    assert data["router_health"]["status"] != "unsupported"
    assert {item["dimensions"]["role"] for item in data["ttft"]["summaries"]} == {
        "decode"
    }
    assert api.model.backend == "nightly-custom"


def test_owner_gets_runtime_contract_and_server_validated_options(monitoring_api):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(
            '/v2/models/9/metrics?instance_ids=12,12&statistic=avg'
            '&view=instances&section=llm&window=30m'
        )
    assert response.status_code == 200
    assert response.json()['source'] == 'engine'
    assert api.runtime.await_args.kwargs['window_seconds'] == 1800
    assert api.runtime.await_args.kwargs['view'] == 'instances'
    assert api.runtime.await_args.kwargs['statistics'] == ('avg',)
    assert api.runtime.await_args.kwargs['summary_only'] is False
    assert [i.id for i in api.runtime.await_args.args[1]] == [12]


def test_route_picker_requests_only_authorized_deployment_summaries(monitoring_api):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(
            '/v2/models/9/metrics?section=llm&window=15m&summary_only=true'
        )
    assert response.status_code == 200
    query = api.runtime.await_args
    assert [i.id for i in query.args[1]] == [12]
    assert query.kwargs['summary_only'] is True
    assert query.kwargs['section'] == 'llm'
    assert query.kwargs['window_seconds'] == 900


@pytest.mark.parametrize('suffix', ['metrics', 'resource-metrics'])
def test_custom_range_delegates_exact_authorized_bounds(monitoring_api, suffix):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(
            f'/v2/models/9/{suffix}?start=1000&end=2000&instance_ids=12'
        )
    assert response.status_code == 200
    collector = api.runtime if suffix == 'metrics' else api.hardware
    assert collector.await_args.kwargs['start'] == 1000
    assert collector.await_args.kwargs['end'] == 2000
    assert collector.await_args.kwargs['window_seconds'] == 1000
    assert [i.id for i in collector.await_args.args[1]] == [12]


@pytest.mark.parametrize('suffix', ['metrics', 'resource-metrics'])
@pytest.mark.parametrize(
    'query',
    [
        'start=1000',
        'end=2000',
        'start=1000&end=1299',
        'start=2000&end=1000',
        'start=nan&end=2000',
        'start=1000&end=inf',
        'start=1000.5&end=2000',
        'start=0&end=604801',
        'start=999999999900&end=999999999999',
    ],
)
def test_invalid_custom_bounds_never_reach_collectors(monitoring_api, suffix, query):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(f'/v2/models/9/{suffix}?{query}')
    assert response.status_code in (400, 422)
    api.runtime.assert_not_awaited()
    api.hardware.assert_not_awaited()


def test_capabilities_are_guarded_and_never_expose_global_storage_contents(
    monitoring_api, monkeypatch
):
    api = monitoring_api
    capabilities = AsyncMock(
        return_value=ModelMonitoringCapabilities(
            model_id=9,
            retention_seconds=1296000,
            retention_known=True,
            retention_source='prometheus_runtimeinfo',
        )
    )
    monkeypatch.setattr(route, 'collect_monitoring_capabilities', capabilities)
    with TestClient(api.app) as client:
        response = client.get('/v2/models/9/monitoring-capabilities')
    assert response.status_code == 200
    body = response.json()
    assert body['model_id'] == 9 and body['supports_custom_range']
    assert body['max_query_seconds'] == 604800
    assert body['retention_seconds'] == 1296000
    assert not any(key in body for key in ('hostname', 'minTime', 'flags', 'metrics'))
    capabilities.reset_mock()
    api.model.owner_principal_id = 43
    with TestClient(api.app) as client:
        response = client.get('/v2/models/9/monitoring-capabilities')
    assert response.status_code == 404
    capabilities.assert_not_awaited()


@pytest.mark.parametrize('view', ['aggregate', 'instances'])
@pytest.mark.parametrize(
    'query,expected',
    [
        ('', ('avg', 'p50', 'p95', 'p99')),
        ('&statistic=avg,p50,p95,p99', ('avg', 'p50', 'p95', 'p99')),
        ('&statistic=p50,p99', ('p50', 'p99')),
        ('&statistic=avg,avg,p99', ('avg', 'p99')),
    ],
)
def test_statistics_selection_keeps_authorized_population_in_both_views(
    monitoring_api, view, query, expected
):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(
            f'/v2/models/9/metrics?instance_ids=12&view={view}{query}'
        )
    assert response.status_code == 200
    assert api.runtime.await_args.kwargs['statistics'] == expected
    assert api.runtime.await_args.kwargs['view'] == view
    assert [i.id for i in api.runtime.await_args.args[1]] == [12]


def test_openapi_has_one_statistics_parameter_with_an_explicit_csv_default(
    monitoring_api,
):
    operation = monitoring_api.app.openapi()['paths']['/v2/models/{id}/metrics']['get']
    parameters = {p['name']: p for p in operation['parameters']}
    assert 'all_statistics' not in parameters
    assert parameters['statistic']['schema']['type'] == 'string'
    assert parameters['statistic']['schema']['default'] == 'avg,p50,p95,p99'
    assert 'pattern' in parameters['statistic']['schema']


def test_resource_endpoint_delegates_the_authorized_population(monitoring_api):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(
            '/v2/models/9/resource-metrics?instance_ids=12&device_id=opaque'
        )
    assert response.status_code == 200
    assert response.json()['source'] == 'hardware'
    assert api.hardware.await_args.kwargs['device_id'] == 'opaque'
    assert api.hardware.await_args.args[0] is api.model
    assert api.hardware.await_args.args[2] is api.ctx


def test_resource_endpoint_delegates_all_devices_flag_with_authorized_population(
    monitoring_api,
):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(
            '/v2/models/9/resource-metrics?all_devices=true&instance_ids=12'
        )
    assert response.status_code == 200
    assert api.hardware.await_args.kwargs['all_devices'] is True
    assert api.hardware.await_args.kwargs['device_id'] is None
    assert [instance.id for instance in api.hardware.await_args.args[1]] == [12]


@pytest.mark.parametrize(
    'suffix', ['metrics', 'resource-metrics', 'monitoring-capabilities']
)
@pytest.mark.parametrize('identity', ['member', 'personal', 'system'])
def test_monitoring_does_not_grant_member_personal_or_system_access(
    monitoring_api,
    suffix,
    identity,
):
    api = monitoring_api
    if identity == 'member':
        api.ctx.org_role = OrgRole.MEMBER
    elif identity == 'personal':
        api.ctx.org_role = None
        api.ctx.current_is_personal_scope = True
    else:
        api.user.kind = PrincipalType.SYSTEM
    with TestClient(api.app) as client:
        response = client.get(f'/v2/models/9/{suffix}')
    assert response.status_code == 403
    api.runtime.assert_not_awaited()
    api.hardware.assert_not_awaited()


@pytest.mark.parametrize('suffix', ['metrics', 'resource-metrics'])
def test_foreign_model_and_foreign_instance_filters_reject_entire_request(
    monitoring_api,
    suffix,
):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get(f'/v2/models/9/{suffix}?instance_ids=12,999')
    assert response.status_code == 404
    api.runtime.assert_not_awaited()
    api.hardware.assert_not_awaited()
    api.model.owner_principal_id = 43
    with TestClient(api.app) as client:
        response = client.get(f'/v2/models/9/{suffix}')
    assert response.status_code == 404


@pytest.mark.parametrize(
    'query',
    [
        'window=1m',
        'window=8d',
        'instance_ids=',
        'instance_ids=12,',
        'instance_ids=0',
        'instance_ids=12%22%7D',
        'instance_ids=' + ','.join(str(i) for i in range(1, 34)),
        'view=everything',
        'role=admin',
        'statistic=max',
        'statistic=',
        'statistic=all',
        'statistic=percentiles',
        'statistic=avg,',
        'statistic=avg,,p99',
        'statistic=avg,max',
        'statistic=avg,p50,p95,p99,avg',
        'section=raw',
    ],
)
def test_invalid_filters_never_reach_prometheus(monitoring_api, query):
    api = monitoring_api
    with TestClient(api.app) as client:
        response = client.get('/v2/models/9/metrics?' + query)
    assert response.status_code in (400, 422)
    api.runtime.assert_not_awaited()


def test_platform_admin_act_as_org_still_cannot_read_another_org(monitoring_api):
    api = monitoring_api
    api.user.is_admin = True
    api.ctx.is_platform_admin = True
    api.model.owner_principal_id = 43
    with TestClient(api.app) as client:
        response = client.get('/v2/models/9/metrics')
    assert response.status_code == 404
    api.ctx.current_principal_id = None
    with TestClient(api.app) as client:
        response = client.get('/v2/models/9/metrics')
    assert response.status_code == 200


def test_monitoring_endpoints_are_not_worker_runtime_allowlist_entries(monitoring_api):
    with TestClient(monitoring_api.app) as client:
        response = client.get('/v2/models/9/metrics')
    assert response.status_code == 200
    assert ('GET', route.get_model_metrics) not in SYSTEM_ROUTES
    assert ('GET', route.get_model_resource_metrics) not in SYSTEM_ROUTES
    assert ('GET', route.get_model_monitoring_capabilities) not in SYSTEM_ROUTES


def test_conductor_monitoring_uses_the_same_ownership_boundary(
    monitoring_api, monkeypatch
):
    api = monitoring_api
    api.instance.role = 'kv-conductor'
    snapshot = AsyncMock(return_value=route.KVConductorStatus(model_id=9))
    monkeypatch.setattr(route, 'router_worker_ips', AsyncMock(return_value={}))
    monkeypatch.setattr(route, 'collect_kv_conductor_status', snapshot)
    with TestClient(api.app) as client:
        response = client.get('/v2/models/9/kv-conductor-status')
        assert response.status_code == 200
        assert response.json() == {'model_id': 9, 'instances': []}
        assert snapshot.await_args.args[1] == [api.instance]
        response = client.get('/v2/models/9/metrics?role=kv-conductor')
        assert response.status_code == 200
        assert api.runtime.await_args.kwargs['role'] == 'kv-conductor'
        api.model.owner_principal_id = 99
        response = client.get('/v2/models/9/kv-conductor-status')
        assert response.status_code == 404
        assert snapshot.await_count == 1
