import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.exporter.exporter import MetricExporter, _metrics_targets
from gpustack.server.cache_provider_catalog import asset_providers
from gpustack.schemas.cache_providers import (
    CacheProvider,
    CacheProviderL2Backend,
    CacheProviderL2Field,
)
from gpustack.schemas.cache_services import (
    CacheServiceConfig,
    CacheServiceL2Storage,
    CacheServiceStateEnum,
)
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import (
    ModelInstanceStateEnum,
    PDModeEnum,
    RoleSpec,
    RoleStatus,
)
from gpustack.schemas.workers import WorkerStateEnum


def _fake_catalog(*providers):
    """Stand in for the catalog read, which hits a table these tests have no
    session for."""

    async def catalog(_session):
        return list(providers)

    return catalog


@pytest.fixture(autouse=True)
def catalog_lookup(monkeypatch):
    """The catalog is a table these tests have no session for; what an
    installation carries is the packaged declarations, which is what it serves
    with no document configured. Tests needing a specific one install it."""

    async def catalog(_session):
        return asset_providers()

    monkeypatch.setattr("gpustack.exporter.exporter.get_cache_providers", catalog)


def _sample_value(metrics, metric_name):
    for metric in metrics:
        if metric.name == metric_name:
            assert len(metric.samples) == 1
            return metric.samples[0].value
    raise AssertionError(f"Metric {metric_name} not found")


def _sample_labels(metrics, metric_name):
    for metric in metrics:
        if metric.name == metric_name:
            assert len(metric.samples) == 1
            return metric.samples[0].labels
    raise AssertionError(f"Metric {metric_name} not found")


def _cluster_with_model(model):
    return SimpleNamespace(
        id=1,
        name="default",
        provider="docker",
        state="ready",
        cluster_workers=[],
        cluster_models=[model],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state',
    [
        ModelInstanceStateEnum.RUNNING,
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.ERROR,
    ],
)
async def test_model_instance_restart_metrics_are_collected(state):
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    latest_restart_time = datetime(2026, 4, 17, 8, 30, tzinfo=timezone.utc)

    instance = SimpleNamespace(
        id=70,
        worker_id=2,
        worker_name="worker-2",
        name="qwen-1",
        state=state,
        restart_count=3,
        last_restart_time=latest_restart_time,
    )
    model = SimpleNamespace(
        id=10,
        name="qwen",
        backend="vllm",
        backend_version="0.8.0",
        source="huggingface",
        model_source_key="Qwen/Qwen2.5-0.5B-Instruct",
        categories=[],
        replicas=1,
        ready_replicas=1,
        instances=[instance],
        extended_kv_cache=None,
    )
    cluster = SimpleNamespace(
        id=1,
        name="default",
        provider="docker",
        state="ready",
        cluster_workers=[],
        cluster_models=[model],
    )

    with (
        patch("gpustack.exporter.exporter.Cluster.all", return_value=[cluster]),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    assert _sample_value(metrics, "gpustack:model_instance_restart_count") == 3
    assert (
        _sample_labels(metrics, "gpustack:model_instance_status")['model_instance_id']
        == '70'
    )
    assert _sample_labels(metrics, "gpustack:model_instance_status")['state'] == state
    assert (
        _sample_value(metrics, "gpustack:model_instance_latest_restart_time")
        == latest_restart_time.timestamp()
    )
    assert _sample_labels(metrics, "gpustack:model_instance_restart_count") == {
        "cluster_id": "1",
        "cluster_name": "default",
        "worker_id": "2",
        "worker_name": "worker-2",
        "model_id": "10",
        "model_name": "qwen",
        "model_instance_name": "qwen-1",
    }


@pytest.mark.asyncio
async def test_model_info_metric_includes_category_label():
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    model = SimpleNamespace(
        id=10,
        name="embedding",
        backend="vllm",
        backend_version="0.8.0",
        source="huggingface",
        model_source_key="BAAI/bge-m3",
        categories=["embedding"],
        replicas=1,
        ready_replicas=1,
        instances=[],
        extended_kv_cache=None,
    )

    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(model)],
        ),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    assert _sample_labels(metrics, "gpustack:model") == {
        "cluster_id": "1",
        "cluster_name": "default",
        "model_id": "10",
        "model_name": "embedding",
        "runtime": "vllm",
        "runtime_version": "0.8.0",
        "source": "huggingface",
        "source_key": "BAAI/bge-m3",
        "category": "embedding",
    }


@pytest.mark.asyncio
async def test_model_info_metric_uses_unknown_for_uncategorized_models():
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    model = SimpleNamespace(
        id=10,
        name="qwen",
        backend="vllm",
        backend_version=None,
        source="huggingface",
        model_source_key="Qwen/Qwen2.5-0.5B-Instruct",
        categories=[],
        replicas=1,
        ready_replicas=1,
        instances=[],
        extended_kv_cache=None,
    )

    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(model)],
        ),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    labels = _sample_labels(metrics, "gpustack:model")
    assert labels["category"] == "unknown"
    assert labels["runtime_version"] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, ""])
async def test_model_info_metric_uses_unknown_when_backend_unset(backend):
    from prometheus_client import CollectorRegistry, generate_latest

    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    model = SimpleNamespace(
        id=10,
        name="no-backend",
        backend=backend,
        backend_version=None,
        source="huggingface",
        model_source_key="Qwen/Qwen3-0.6B",
        categories=[],
        replicas=0,
        ready_replicas=0,
        instances=[],
        extended_kv_cache=None,
    )

    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(model)],
        ),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    labels = _sample_labels(metrics, "gpustack:model")
    assert labels["runtime"] == "unknown"
    assert labels["runtime_version"] == "unknown"

    exporter._cache_metrics = (metrics, 1e18)
    registry = CollectorRegistry()
    registry.register(exporter)
    rendered = generate_latest(registry).decode("utf-8")
    assert 'runtime="unknown"' in rendered


class _NoopSession:
    async def __aenter__(self):
        return SimpleNamespace()

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_generate_metrics_cache_survives_transient_db_error(monkeypatch):
    """A transient DB error while refreshing the cache must not escape the
    loop. If it did, the exception would propagate through the server's
    asyncio.gather and take the whole process down (the #5839 restart). The
    loop should keep the last cache and retry on the next tick.
    """
    exporter = MetricExporter(SimpleNamespace(metrics_port=10162))
    previous_snapshot = ([], 100)
    exporter._cache_metrics = previous_snapshot

    collect_calls = {"n": 0}

    async def _boom(session):
        collect_calls["n"] += 1
        raise TimeoutError(
            "QueuePool limit of size 30 overflow 20 reached, connection timed out"
        )

    async def _sleep_then_stop(_seconds):
        # Break the otherwise-infinite loop the way a real shutdown would.
        raise asyncio.CancelledError()

    monkeypatch.setattr(exporter, "_collect_metrics", _boom)
    monkeypatch.setattr(
        "gpustack.exporter.exporter.async_session", lambda: _NoopSession()
    )
    monkeypatch.setattr("gpustack.exporter.exporter.asyncio.sleep", _sleep_then_stop)

    # The transient error is swallowed; the loop proceeds to the sleep, where
    # our stand-in raises CancelledError to end the test. CancelledError itself
    # must propagate (clean shutdown), unlike the DB error.
    with pytest.raises(asyncio.CancelledError):
        await exporter.generate_metrics_cache()

    assert collect_calls["n"] == 1  # ran once, error swallowed, reached sleep
    assert exporter._cache_metrics is previous_snapshot


@pytest.mark.asyncio
async def test_cache_service_attached_model_relation_metric():
    """A model whose extended_kv_cache attaches to a shared cache service
    yields the relation series dashboards join on; local-mode and
    dangling-service models yield none."""
    from gpustack.schemas.models import ExtendedKVCacheConfig, KVCacheModeEnum

    exporter = MetricExporter(SimpleNamespace(metrics_port=10163))

    def _model(mid, name, kv_cache):
        return SimpleNamespace(
            id=mid,
            name=name,
            backend="vllm",
            backend_version="0.8.0",
            source="huggingface",
            model_source_key=name,
            categories=[],
            replicas=1,
            ready_replicas=1,
            instances=[],
            extended_kv_cache=kv_cache,
        )

    attached = _model(
        10,
        "qwen-shared",
        ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=3
        ),
    )
    local = _model(
        11,
        "qwen-local",
        ExtendedKVCacheConfig(enabled=True, mode=KVCacheModeEnum.LOCAL),
    )
    dangling = _model(
        12,
        "qwen-dangling",
        ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=99
        ),
    )
    cluster = SimpleNamespace(
        id=1,
        name="default",
        provider="docker",
        state="ready",
        cluster_workers=[],
        cluster_models=[attached, local, dangling],
    )
    service = SimpleNamespace(id=3, name="shared-lmcache")

    with (
        patch("gpustack.exporter.exporter.Cluster.all", return_value=[cluster]),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[service],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    assert _sample_labels(metrics, "gpustack:cache_service_attached_model") == {
        "cluster_id": "1",
        "cluster_name": "default",
        "cache_service_id": "3",
        "cache_service_name": "shared-lmcache",
        "model_id": "10",
        "model_name": "qwen-shared",
    }


# ---- cache-service scrape targets ----


def _worker(**overrides):
    fields = dict(
        id=2,
        name="worker-2",
        cluster_id=1,
        cluster=SimpleNamespace(name="default"),
        state=WorkerStateEnum.READY,
        metrics_port=10151,
        advertise_address="10.0.0.5",
        ip="192.168.1.5",
        proxy_mode=ModelInstanceProxyModeEnum.DIRECT,
        deleted_at=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _cache_service(**overrides):
    fields = dict(
        id=3,
        name="shared-lmcache",
        provider_name="LMCache",
        provider_version=None,
        state=CacheServiceStateEnum.RUNNING,
        cluster_id=1,
        worker_id=2,
        endpoint=None,
        config=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _instance(**overrides):
    fields = dict(
        id=31,
        cache_service_id=3,
        worker_id=2,
        # LMCache's cache servers are its "server" component, the one
        # that declares it serves the metrics.
        component="server",
        state=CacheServiceStateEnum.RUNNING,
        ports={"port": 40010, "metrics": 40011},
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _patch_target_sources(
    monkeypatch, workers, services, clusters=None, instances=None
):
    if clusters is None:
        clusters = [SimpleNamespace(id=1, name="default")]
    monkeypatch.setattr(
        "gpustack.exporter.exporter.Worker.all", AsyncMock(return_value=workers)
    )
    services_mock = AsyncMock(return_value=services)
    monkeypatch.setattr(
        "gpustack.exporter.exporter.CacheService.all_by_fields", services_mock
    )
    monkeypatch.setattr(
        "gpustack.exporter.exporter.CacheServiceInstance.all_by_fields",
        AsyncMock(return_value=instances or []),
    )
    monkeypatch.setattr(
        "gpustack.exporter.exporter.Cluster.all", AsyncMock(return_value=clusters)
    )
    return services_mock


def _cache_groups(targets):
    return [
        group
        for group in targets
        if group["labels"].get("gpustack_target_type") == "cache-service"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proxy_mode,address",
    [
        (ModelInstanceProxyModeEnum.DIRECT, "10.0.0.5"),
        (ModelInstanceProxyModeEnum.TUNNEL, "192.168.1.5"),
    ],
)
async def test_worker_scrape_target_survives_management_health_failure(
    monkeypatch, proxy_mode, address
):
    worker = _worker(proxy_mode=proxy_mode)
    _patch_target_sources(monkeypatch, workers=[worker], services=[])
    is_proxy = proxy_mode == ModelInstanceProxyModeEnum.TUNNEL
    expected = [
        {
            "labels": {"cluster_id": "1", "cluster_name": "default"},
            "targets": [f"{address}:10151"],
        }
    ]

    assert await _metrics_targets(SimpleNamespace(), is_proxy) == expected
    worker.state = WorkerStateEnum.UNREACHABLE
    assert await _metrics_targets(SimpleNamespace(), is_proxy) == expected
    assert await _metrics_targets(SimpleNamespace(), not is_proxy) == []

    worker.state = WorkerStateEnum.NOT_READY
    assert await _metrics_targets(SimpleNamespace(), is_proxy) == []
    worker.state = WorkerStateEnum.UNREACHABLE
    worker.deleted_at = datetime.now(timezone.utc)
    assert await _metrics_targets(SimpleNamespace(), is_proxy) == []


@pytest.mark.asyncio
async def test_managed_cache_service_yields_direct_target_per_instance(monkeypatch):
    services_mock = _patch_target_sources(
        monkeypatch,
        workers=[_worker()],
        services=[_cache_service()],
        instances=[_instance()],
    )

    targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=False)

    cache_groups = _cache_groups(targets)
    assert cache_groups == [
        {
            "labels": {
                "cluster_id": "1",
                "cluster_name": "default",
                "cache_service_id": "3",
                "cache_service_name": "shared-lmcache",
                "provider": "LMCache",
                "gpustack_target_type": "cache-service",
                "worker_name": "worker-2",
                "cache_service_instance_id": "31",
                "__metrics_path__": "/cache-service-metrics/31",
            },
            "targets": ["10.0.0.5:10151"],
        }
    ]
    # Only running services are considered; the state filter lives in the
    # query, so pin it there.
    assert services_mock.await_args.kwargs["fields"] == {
        "state": CacheServiceStateEnum.RUNNING
    }

    # A direct-mode worker's cache service must not leak onto the proxy list.
    proxy_targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=True)
    assert _cache_groups(proxy_targets) == []


@pytest.mark.asyncio
async def test_managed_cache_service_emits_group_per_instance(monkeypatch):
    """A per-node service is scraped on every worker that runs one of its
    instances, each group labeled with that instance's identity."""
    workers = [
        _worker(id=2, name="node-a", advertise_address="10.0.0.5"),
        _worker(id=3, name="node-b", advertise_address="10.0.0.6"),
    ]
    instances = [
        _instance(id=31, worker_id=2, ports={"metrics": 40011}),
        _instance(id=32, worker_id=3, ports={"metrics": 40021}),
    ]
    _patch_target_sources(
        monkeypatch, workers=workers, services=[_cache_service()], instances=instances
    )

    targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=False)

    groups = _cache_groups(targets)
    assert [
        (
            g["labels"]["worker_name"],
            g["labels"]["cache_service_instance_id"],
            g["labels"]["__metrics_path__"],
            g["targets"],
        )
        for g in groups
    ] == [
        ("node-a", "31", "/cache-service-metrics/31", ["10.0.0.5:10151"]),
        ("node-b", "32", "/cache-service-metrics/32", ["10.0.0.6:10151"]),
    ]
    for group in groups:
        assert group["labels"]["cache_service_id"] == "3"


@pytest.mark.asyncio
async def test_managed_cache_service_instance_follows_its_workers_proxy_split(
    monkeypatch,
):
    """The direct/proxy split is decided per instance by the worker that
    runs it, so a service spanning mixed-mode workers lands on both lists."""
    workers = [
        _worker(id=2, name="direct-node"),
        _worker(
            id=3,
            name="tunnel-node",
            ip="192.168.1.6",
            proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
        ),
    ]
    instances = [
        _instance(id=31, worker_id=2, ports={"metrics": 40011}),
        _instance(id=32, worker_id=3, ports={"metrics": 40021}),
    ]
    _patch_target_sources(
        monkeypatch, workers=workers, services=[_cache_service()], instances=instances
    )

    direct = await _metrics_targets(session=SimpleNamespace(), is_proxy=False)
    proxied = await _metrics_targets(session=SimpleNamespace(), is_proxy=True)

    (direct_group,) = _cache_groups(direct)
    assert direct_group["targets"] == ["10.0.0.5:10151"]
    assert direct_group["labels"]["__metrics_path__"] == "/cache-service-metrics/31"
    (proxy_group,) = _cache_groups(proxied)
    # Proxied scrapes go through the server tunnel, which addresses the
    # worker by its private IP.
    assert proxy_group["targets"] == ["192.168.1.6:10151"]
    assert proxy_group["labels"]["__metrics_path__"] == "/cache-service-metrics/32"
    assert proxy_group["labels"]["cache_service_instance_id"] == "32"


@pytest.mark.asyncio
async def test_uncollectable_cache_services_are_excluded(monkeypatch):
    """A provider the catalog does not know declares no metrics, so its
    service is not a scrape target."""
    _patch_target_sources(
        monkeypatch,
        workers=[_worker()],
        services=[_cache_service(provider_name="NoSuchProvider")],
        instances=[_instance()],
    )

    for is_proxy in (False, True):
        targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=is_proxy)
        assert _cache_groups(targets) == []


def _l2_metrics_provider() -> CacheProvider:
    """A managed provider whose L2 backend declares a metrics_target
    field — the generic mechanism a storage-partner declaration can use
    to scrape its cluster (no shipped provider uses it this version)."""
    return CacheProvider(
        name="StubCache",
        supported_modes=["managed"],
        default_version="v1",
        versions={"v1": {"image": "stub/cache:v1"}},
        l2_backends={
            "stub_store": CacheProviderL2Backend(
                fields=[
                    CacheProviderL2Field(name="base_path", required=True),
                    CacheProviderL2Field(name="metrics_endpoint", metrics_target=True),
                ]
            )
        },
    )


@pytest.mark.asyncio
async def test_l2_metrics_target_field_adds_direct_scrape_target(monkeypatch):
    """A metrics_target-flagged L2 backend field becomes its own scrape
    target group labeled with the backend, independent of the engine's
    per-instance targets."""
    monkeypatch.setattr(
        "gpustack.exporter.exporter.get_cache_providers",
        _fake_catalog(_l2_metrics_provider()),
    )
    service = _cache_service(
        provider_name="StubCache",
        config=CacheServiceConfig(
            l2_storages=[
                CacheServiceL2Storage(
                    backend="stub_store",
                    params={
                        "base_path": "/mnt/cache",
                        "metrics_endpoint": "10.0.0.20:9100",
                    },
                )
            ]
        ),
    )
    _patch_target_sources(monkeypatch, workers=[], services=[service])

    targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=False)

    (group,) = _cache_groups(targets)
    assert group["targets"] == ["10.0.0.20:9100"]
    assert group["labels"]["cache_l2_backend"] == "stub_store"
    assert group["labels"]["provider"] == "StubCache"
    assert "__metrics_path__" not in group["labels"]
    assert "__scheme__" not in group["labels"]

    # The storage endpoint lives outside the workers' networks: direct only.
    proxy_targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=True)
    assert _cache_groups(proxy_targets) == []


@pytest.mark.asyncio
async def test_l2_metrics_target_accepts_full_url(monkeypatch):
    monkeypatch.setattr(
        "gpustack.exporter.exporter.get_cache_providers",
        _fake_catalog(_l2_metrics_provider()),
    )
    service = _cache_service(
        provider_name="StubCache",
        config=CacheServiceConfig(
            l2_storages=[
                CacheServiceL2Storage(
                    backend="stub_store",
                    params={
                        "base_path": "/mnt/cache",
                        "metrics_endpoint": "https://store.example.com:9443/store/metrics",
                    },
                )
            ]
        ),
    )
    _patch_target_sources(monkeypatch, workers=[], services=[service])

    targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=False)

    (group,) = _cache_groups(targets)
    assert group["targets"] == ["store.example.com:9443"]
    assert group["labels"]["__metrics_path__"] == "/store/metrics"
    assert group["labels"]["__scheme__"] == "https"


@pytest.mark.asyncio
async def test_managed_cache_service_excluded_when_worker_metrics_disabled(monkeypatch):
    """A worker with its metrics exporter disabled cannot relay local cache
    service metrics."""
    _patch_target_sources(
        monkeypatch,
        workers=[_worker(metrics_port=-1)],
        services=[_cache_service()],
        instances=[_instance()],
    )

    for is_proxy in (False, True):
        targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=is_proxy)
        assert _cache_groups(targets) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instances",
    [
        # No running instances, nothing to scrape.
        [],
        # Instance without an allocated metrics port cannot be scraped.
        [_instance(ports={})],
        # Instance whose worker is gone has no scrape address.
        [_instance(worker_id=99)],
    ],
)
async def test_uncollectable_managed_instances_are_excluded(monkeypatch, instances):
    _patch_target_sources(
        monkeypatch,
        workers=[_worker()],
        services=[_cache_service()],
        instances=instances,
    )

    for is_proxy in (False, True):
        targets = await _metrics_targets(session=SimpleNamespace(), is_proxy=is_proxy)
        assert _cache_groups(targets) == []


def _pd_model(mode, **overrides):
    fields = dict(
        id=10,
        name="glm",
        backend="vllm",
        backend_version="0.23.0",
        source="huggingface",
        model_source_key="zai-org/GLM-4.5-Air",
        categories=[],
        replicas=2,
        ready_replicas=2,
        instances=[],
        extended_kv_cache=None,
        disaggregation=SimpleNamespace(mode=mode),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


async def _collect_model_metrics(model):
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(model)],
        ),
        patch("gpustack.exporter.exporter.CacheService.all_by_fields", return_value=[]),
    ):
        return await exporter._collect_metrics(session=SimpleNamespace())


@pytest.mark.asyncio
async def test_plain_model_ignores_previous_role_status_after_disabling_pd():
    model = _pd_model(
        PDModeEnum.VLLM_NIXL,
        roles=[],
        role_status={"encoder": RoleStatus(desired=1, ready=0)},
    )
    model.disaggregation = None
    metrics = await _collect_model_metrics(model)

    assert _sample_value(metrics, "gpustack:model_desired_instances") == 2
    assert _sample_value(metrics, "gpustack:model_unready_instances") == 0
    for metric in metrics:
        if metric.name.startswith("gpustack:model_role_"):
            assert not metric.samples


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved_encoder, active_encoder, stale",
    [
        pytest.param(False, True, True, id="rollback-to-pd-without-restart"),
        pytest.param(True, False, True, id="save-epd-without-restart"),
        pytest.param(False, True, None, id="rollback-before-stale-flag"),
        pytest.param(True, False, False, id="save-before-stale-flag"),
    ],
)
async def test_metrics_follow_active_topology_until_restart(
    saved_encoder, active_encoder, stale
):
    roles = [RoleSpec(name="prefill", replicas=1), RoleSpec(name="decode", replicas=1)]
    if saved_encoder:
        roles.append(RoleSpec(name="encoder", replicas=1))
    statuses = {
        name: RoleStatus(desired=1, ready=1) for name in ("prefill", "decode", "router")
    }
    if active_encoder:
        statuses["encoder"] = RoleStatus(desired=1, ready=0)
    model = _pd_model(
        PDModeEnum.VLLM_NIXL,
        replicas=1,
        ready_replicas=3,
        roles=roles,
        role_status=statuses,
        stale=stale,
    )
    metrics = await _collect_model_metrics(model)

    assert _sample_value(metrics, "gpustack:model_desired_instances") == len(statuses)
    assert _sample_value(metrics, "gpustack:model_running_instances") == 3
    assert _sample_value(metrics, "gpustack:model_unready_instances") == int(
        active_encoder
    )
    for kind in ("desired", "ready"):
        metric = next(
            m for m in metrics if m.name == f"gpustack:model_role_{kind}_instances"
        )
        assert {s.labels["role"]: s.value for s in metric.samples} == {
            name: getattr(status, kind) for name, status in statuses.items()
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replicas, running, targets, ready, expected",
    [
        # Replica counts on ordinary deployments are already instance counts.
        (3, 2, (), (), (3, 1)),
        (None, None, (), (), (0, 0)),
        (1, 2, (), (), (1, 0)),
        (0, 1, (), (), (0, 0)),
        (1, 3, (1, 1, 1), (1, 1, 1), (3, 0)),
        # The execution plan can add a router and a KV conductor to 1P1D.
        (1, 3, (1, 1), (1, 1, 1), (3, 0)),
        (1, 2, (1, 1), (1, 1, 0), (3, 1)),
        (1, 3, (1, 1), (1, 1, 1, 0), (4, 1)),
        (0, 1, (1, 1), (0, 0, 1, 0), (0, 0)),
        (1, 5, (3, 1, 1), (3, 1, 1), (5, 0)),
        # Extra or draining prefill members cannot cover a missing decoder.
        (1, 3, (1, 1, 1), (2, 0, 1), (3, 1)),
        (1, 3, (1, 1, 1), (1, 0, 1), (3, 1)),
        # The spec is authoritative before status arrives and during a resize.
        (1, 0, (1, 1, 1), (), (3, 3)),
        (1, 3, (2, 1, 1), (1, 1, 1), (4, 1)),
        (1, 3, (1, 1, 2), (1, 1, 1), (4, 1)),
        (0, 2, (2, 1, 1), (1, 1, 0), (0, 0)),
    ],
)
async def test_model_instance_counts(replicas, running, targets, ready, expected):
    names = ("prefill", "decode", "router", "kv-conductor")
    model = _pd_model(
        PDModeEnum.VLLM_NIXL,
        replicas=replicas,
        ready_replicas=running,
        roles=[RoleSpec(name=k, replicas=v) for k, v in zip(names, targets)],
        role_status={k: RoleStatus(desired=1, ready=v) for k, v in zip(names, ready)}
        or None,
    )
    if not targets:
        model.disaggregation = None
    metrics = await _collect_model_metrics(model)
    desired, unready = expected
    assert _sample_value(metrics, "gpustack:model_desired_instances") == desired
    assert _sample_value(metrics, "gpustack:model_running_instances") == (running or 0)
    assert _sample_value(metrics, "gpustack:model_unready_instances") == unready
    # Roles present only in the execution status have a single managed replica.
    expected_desired = dict.fromkeys(names[: len(ready)], 1)
    expected_desired.update(zip(names, targets))
    if not replicas:
        expected_desired = dict.fromkeys(expected_desired, 0)
    expected_ready = dict.fromkeys(expected_desired, 0)
    expected_ready.update(zip(names, ready))
    for kind, expected_counts in [
        ("desired", expected_desired),
        ("ready", expected_ready),
    ]:
        metric = next(
            m for m in metrics if m.name == f"gpustack:model_role_{kind}_instances"
        )
        assert {s.labels["role"]: s.value for s in metric.samples} == expected_counts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, expected_role",
    [
        # NIXL pulls, so the completed transfer is counted on decode.
        (PDModeEnum.VLLM_NIXL, "decode"),
        # SGLang pushes, so prefill is the sender -- and writes nothing at all
        # unless the connector reports a transfer size. Decode records the
        # handshake unconditionally, so decode is the readable side.
        (PDModeEnum.SGLANG_MOONCAKE, "decode"),
        (PDModeEnum.SGLANG_NIXL, "decode"),
        (PDModeEnum.VLLM_ASCEND_MOONCAKE, "decode"),
        # The connector is the user's own, so the catalog cannot answer and
        # the series still has to exist -- an absent one blanks every
        # transfer panel, which reads as a broken group.
        (PDModeEnum.CUSTOM, "decode"),
    ],
)
async def test_pd_mode_info_carries_the_role_that_counts_kv_transfers(
    mode, expected_role
):
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))

    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(_pd_model(mode))],
        ),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    assert _sample_labels(metrics, "gpustack:pd_mode") == {
        "cluster_id": "1",
        "cluster_name": "default",
        "model_id": "10",
        "model_name": "glm",
        "mode": mode.value,
        "kv_counted_role": expected_role,
    }


@pytest.mark.asyncio
async def test_aggregated_models_publish_no_pd_mode_series():
    """The dashboard's model list is PD-only, and a series here would put an
    aggregated deployment in front of panels that have nothing to say about
    it."""
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    model = _pd_model(PDModeEnum.VLLM_NIXL, disaggregation=None)

    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(model)],
        ),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[],
        ),
    ):
        metrics = await exporter._collect_metrics(session=SimpleNamespace())

    pd_mode = next(m for m in metrics if m.name == "gpustack:pd_mode")
    assert pd_mode.samples == []


@pytest.mark.asyncio
@pytest.mark.parametrize("decode_service", [None, 3, 4])
@pytest.mark.parametrize(
    "injected,live,expected_attached",
    [(True, True, 1), (False, None, 0), (True, False, 0)],
)
async def test_pd_cache_metrics_follow_role_references(
    decode_service, injected, live, expected_attached
):
    from gpustack.schemas.models import ExtendedKVCacheConfig, RoleSpec

    def shared(service_id):
        return ExtendedKVCacheConfig(
            enabled=True, mode="shared", cache_service_id=service_id
        )

    model = SimpleNamespace(
        id=10,
        name="qwen-pd",
        backend="vllm",
        backend_version="0.8.0",
        source="huggingface",
        model_source_key="qwen",
        categories=[],
        replicas=1,
        ready_replicas=1,
        extended_kv_cache=None,
        roles=[
            RoleSpec(name="prefill", extended_kv_cache=shared(3)),
            RoleSpec(
                name="decode",
                extended_kv_cache=shared(decode_service) if decode_service else None,
            ),
            RoleSpec(name="router"),
        ],
        instances=[
            SimpleNamespace(
                id=index,
                role=role,
                name=f"qwen-{role}",
                worker_id=2,
                worker_name="worker-2",
                state=ModelInstanceStateEnum.RUNNING,
                restart_count=0,
                last_restart_time=None,
                cache_config=SimpleNamespace(injected=injected, endpoint_live=live),
            )
            for index, role in enumerate(("prefill", "decode", "router"), start=1)
        ],
    )
    with (
        patch(
            "gpustack.exporter.exporter.Cluster.all",
            return_value=[_cluster_with_model(model)],
        ),
        patch(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            return_value=[
                SimpleNamespace(id=3, name="cache-3"),
                SimpleNamespace(id=4, name="cache-4"),
            ],
        ),
    ):
        metrics = await MetricExporter(
            SimpleNamespace(metrics_port=10163)
        )._collect_metrics(session=SimpleNamespace())

    relations = next(
        m for m in metrics if m.name == "gpustack:cache_service_attached_model"
    ).samples
    expected_services = {3, decode_service} if decode_service else {3}
    assert len(relations) == len(expected_services)
    assert {sample.labels["cache_service_id"] for sample in relations} == {
        str(service_id) for service_id in expected_services
    }
    attachments = next(
        m for m in metrics if m.name == "gpustack:model_instance_cache_attached"
    ).samples
    assert {
        sample.labels["model_instance_name"]: sample.value for sample in attachments
    } == {
        f"qwen-{role}": expected_attached
        for role in (["prefill", "decode"] if decode_service else ["prefill"])
    }


def _runtime_instance(workloads, **overrides):
    from gpustack.schemas.models import DistributedServers, ModelInstance

    fields = dict(
        id=100,
        model_id=10,
        name='runtime-instance',
        cluster_id=1,
        worker_id=1,
        worker_name='primary',
        state='starting',
        restart_count=4,
        gpu_indexes=[3, 8],
        distributed_servers=DistributedServers(workloads=workloads),
    )
    fields.update(overrides)
    return ModelInstance(**fields)


async def _runtime_info(instance, **model_overrides):
    model = _pd_model(
        None, disaggregation=None, instances=[instance], **model_overrides
    )
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    cluster = _cluster_with_model(model)
    cluster.cluster_workers = [
        SimpleNamespace(id=i, name=name, state='ready', labels={})
        for i, name in ((1, 'current-owner'), (2, 'current-headless'))
    ]
    with (
        patch(
            'gpustack.exporter.exporter.Cluster.all',
            return_value=[cluster],
        ),
        patch('gpustack.exporter.exporter.CacheService.all_by_fields', return_value=[]),
    ):
        metrics = await exporter._collect_metrics(SimpleNamespace())
    return exporter, metrics


@pytest.mark.asyncio
async def test_source_and_placement_info_separate_api_owner_and_headless_devices():
    from tests.utils.model import new_model_instance_workload

    tasks = [new_model_instance_workload(1, 2), new_model_instance_workload(2, 2, 1)]
    tasks[0]['dp_rank_placements'][0]['gpu_indexes'] = [3, 8]
    tasks[1]['dp_rank_placements'][0]['gpu_indexes'] = [7]
    _, metrics = await _runtime_info(_runtime_instance(tasks))
    source = next(
        m for m in metrics if m.name == 'gpustack:model_instance_source'
    ).samples
    placements = next(
        m for m in metrics if m.name == 'gpustack:model_instance_placement'
    ).samples
    assert len(source) == 1
    assert source[0].labels['worker_id'] == '1'
    assert source[0].labels['worker_name'] == 'current-owner'
    assert source[0].labels['endpoint_dp_rank'] == '2'
    assert source[0].labels['workload_state'] == 'pending'
    assert source[0].labels['ready'] == 'false'
    assert source[0].labels['restart_count'] == '4'
    assert source[0].labels['model_instance_id'] == '100'
    assert set(source[0].labels) == {
        'cluster_id',
        'cluster_name',
        'model_id',
        'model_name',
        'model_instance_id',
        'model_instance_name',
        'restart_count',
        'source_kind',
        'source_name',
        'endpoint_dp_rank',
        'worker_id',
        'worker_name',
        'workload_name',
        'workload_state',
        'ready',
    }
    assert {
        (s.labels['placement_worker_id'], s.labels['node_rank'], s.labels['gpu_index'])
        for s in placements
    } == {('1', '0', '3'), ('1', '0', '8'), ('2', '1', '7')}
    assert {s.labels['source_worker_id'] for s in placements} == {'1'}
    assert all(
        set(s.labels)
        == {
            'cluster_id',
            'cluster_name',
            'model_id',
            'model_name',
            'model_instance_id',
            'model_instance_name',
            'restart_count',
            'source_kind',
            'source_name',
            'endpoint_dp_rank',
            'source_worker_id',
            'placement_worker_id',
            'placement_worker_name',
            'workload_name',
            'gpu_index',
            'node_rank',
        }
        for s in placements
    )
    assert all(s.value == 1 for s in source + placements)


@pytest.mark.asyncio
async def test_sglang_shared_allocation_info_has_no_invented_native_ranks_or_smg_gpu():
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    instance = _runtime_instance(
        [
            dict(
                name='engine-main',
                worker_id=1,
                state='failed',
                component={'kind': 'sglang_engine', 'api_port': 40000, 'dp_size': 4},
            ),
            dict(
                name='engine-headless',
                worker_id=2,
                state='running',
                component={'kind': 'sglang_engine'},
            ),
            dict(
                name='smg',
                worker_id=1,
                state='pending',
                component={
                    'kind': 'sglang_smg',
                    'api_port': 41000,
                    'metrics_port': 42000,
                    'attempt': 3,
                },
            ),
        ]
    )
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=2, worker_name='second', gpu_indexes=[7]
        )
    ]
    exporter, metrics = await _runtime_info(instance)
    source = next(
        m for m in metrics if m.name == 'gpustack:model_instance_source'
    ).samples
    placements = next(
        m for m in metrics if m.name == 'gpustack:model_instance_placement'
    ).samples
    assert {(s.labels['source_kind'], s.labels['workload_state']) for s in source} == {
        ('sglang_engine', 'failed'),
        ('sglang_smg', 'pending'),
    }
    assert (
        next(s for s in source if s.labels['source_kind'] == 'sglang_smg').labels[
            'component_attempt'
        ]
        == '3'
    )
    assert len(placements) == 3
    assert {s.labels['source_kind'] for s in placements} == {'sglang_engine'}
    assert all(
        not ({'endpoint_dp_rank', 'dp_rank', 'tp_rank', 'node_rank'} & s.labels.keys())
        for s in placements
    )
    from prometheus_client import CollectorRegistry, generate_latest
    from prometheus_client.parser import text_string_to_metric_families

    exporter._cache_metrics = (metrics, 100)
    with patch('gpustack.exporter.exporter.monotonic', return_value=100):
        registry = CollectorRegistry()
        registry.register(exporter)
        samples = [
            s
            for f in text_string_to_metric_families(generate_latest(registry).decode())
            for s in f.samples
        ]
    identities = [(s.name, tuple(sorted(s.labels.items()))) for s in samples]
    assert len(identities) == len(set(identities))


@pytest.mark.asyncio
async def test_only_new_runtime_info_expires_when_server_snapshot_stops(monkeypatch):
    from tests.utils.model import new_model_instance_workload
    from prometheus_client import CollectorRegistry, generate_latest
    import gpustack.exporter.exporter as module

    exporter, metrics = await _runtime_info(
        _runtime_instance([new_model_instance_workload()])
    )
    clock = [100]
    monkeypatch.setattr(module, 'monotonic', lambda: clock[0])
    exporter._cache_metrics = (metrics, clock[0])
    registry = CollectorRegistry()
    registry.register(exporter)
    assert b'gpustack:model_instance_source_info{' in generate_latest(registry)
    clock[0] = 129
    assert b'gpustack:model_instance_placement_info{' in generate_latest(registry)
    clock[0] = 130
    rendered = generate_latest(registry)
    assert b'gpustack:model_instance_source_info{' not in rendered
    assert b'gpustack:model_instance_placement_info{' not in rendered
    assert b'gpustack:model_instance_restart_count{' in rendered


@pytest.mark.asyncio
async def test_info_refresh_failure_does_not_renew_freshness_and_empty_refresh_clears(
    monkeypatch,
):
    from tests.utils.model import new_model_instance_workload
    import gpustack.exporter.exporter as module

    exporter, metrics = await _runtime_info(
        _runtime_instance([new_model_instance_workload()])
    )
    exporter._cache_metrics = (metrics, 100)
    clock = [129]
    monkeypatch.setattr(module, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'async_session', lambda: _NoopSession())
    monkeypatch.setattr(
        exporter,
        '_collect_metrics',
        AsyncMock(side_effect=RuntimeError('DB unavailable')),
    )

    async def stop(_seconds):
        clock[0] += 2
        raise asyncio.CancelledError()

    monkeypatch.setattr(module.asyncio, 'sleep', stop)
    with pytest.raises(asyncio.CancelledError):
        await exporter.generate_metrics_cache()
    assert exporter._cache_metrics == (metrics, 100)
    assert all(m.name not in module._RUNTIME_INFO_FAMILIES for m in exporter.collect())
    monkeypatch.setattr(exporter, '_collect_metrics', AsyncMock(return_value=[]))
    with pytest.raises(asyncio.CancelledError):
        await exporter.generate_metrics_cache()
    assert list(exporter.collect()) == []


@pytest.mark.asyncio
async def test_info_snapshot_replaces_epoch_attempt_and_empty_managed_inventory():
    instance = _runtime_instance(
        [
            dict(
                name='engine',
                worker_id=1,
                state='running',
                component={
                    'kind': 'sglang_engine',
                    'api_port': 40000,
                    'dp_size': 4,
                    'ready': True,
                },
            ),
            dict(
                name='smg',
                worker_id=1,
                state='pending',
                component={
                    'kind': 'sglang_smg',
                    'api_port': 41000,
                    'metrics_port': 42000,
                    'attempt': 3,
                },
            ),
        ]
    )
    _, metrics = await _runtime_info(instance)
    before = next(
        m for m in metrics if m.name == 'gpustack:model_instance_source'
    ).samples
    assert {s.labels.get('component_attempt') for s in before} == {None, '3'}
    instance.restart_count = 5
    instance.distributed_servers.workloads[1].component.attempt = 4
    _, metrics = await _runtime_info(instance)
    after = next(
        m for m in metrics if m.name == 'gpustack:model_instance_source'
    ).samples
    assert {s.labels['restart_count'] for s in after} == {'5'}
    assert {s.labels.get('component_attempt') for s in after} == {None, '4'}
    instance.distributed_servers.workloads = []
    instance.distributed_servers.orchestration_mode = "managed"
    _, metrics = await _runtime_info(instance)
    assert all(
        not m.samples
        for m in metrics
        if m.name
        in ('gpustack:model_instance_source', 'gpustack:model_instance_placement')
    )


@pytest.mark.asyncio
async def test_legacy_source_inventory_preserves_named_metrics_port_without_rank():
    instance = _runtime_instance(
        None,
        state='running',
        port=40020,
        ports=[40020, 40030],
        named_ports={'prometheus': {'base': 40030}},
    )
    _, metrics = await _runtime_info(instance)
    source = next(
        m for m in metrics if m.name == 'gpustack:model_instance_source'
    ).samples
    assert len(source) == 1
    assert source[0].labels['source_kind'] == 'legacy'
    assert 'endpoint_dp_rank' not in source[0].labels
    assert 'ready' not in source[0].labels
    assert 'dp_size' not in source[0].labels


@pytest.mark.asyncio
async def test_incomplete_new_info_does_not_discard_existing_instance_metrics():
    instance = SimpleNamespace(
        id=100,
        model_id=10,
        name='incomplete',
        worker_id=1,
        worker_name='primary',
        state='running',
        restart_count=4,
        last_restart_time=None,
    )
    _, metrics = await _runtime_info(instance)
    assert _sample_value(metrics, 'gpustack:model_instance_restart_count') == 4
    assert all(
        not m.samples
        for m in metrics
        if m.name
        in ('gpustack:model_instance_source', 'gpustack:model_instance_placement')
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('cross_worker', [False, True])
async def test_hybrid_shared_api_device_info_uses_existing_topology(cross_worker):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from tests.worker.test_runtime_metrics import _hybrid_tasks

    tasks = _hybrid_tasks()
    if not cross_worker:
        tasks = [tasks[0], tasks[2]]
        for task in tasks:
            task['component']['dp_size'] = 2
    instance = _runtime_instance(tasks, gpu_indexes=[0, 2, 4, 6])
    allocations = {2: [1, 3, 5, 7], 3: [0, 1, 2, 3], 4: [4, 5, 6, 7]}
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=i, gpu_indexes=gpus)
        for i, gpus in allocations.items()
        if cross_worker or i == 3
    ]
    from gpustack.schemas.models import ModelConfigSnapshot, ModelInstanceLaunchIdentity

    instance.pid = 123
    instance.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=[
            '--data-parallel-hybrid-lb',
            '--tensor-parallel-size',
            '8' if cross_worker else '2',
            '--data-parallel-size',
            '2' if cross_worker else '4',
            '--data-parallel-size-local',
            '1' if cross_worker else '2',
        ],
        launch_identity=ModelInstanceLaunchIdentity.from_instance(instance),
    )
    _, metrics = await _runtime_info(
        instance,
        backend_parameters=[
            '--data-parallel-hybrid-lb',
            '--tensor-parallel-size',
            '8' if cross_worker else '2',
            '--data-parallel-size',
            '2' if cross_worker else '4',
            '--data-parallel-size-local',
            '1' if cross_worker else '2',
        ],
    )
    sources = next(
        m for m in metrics if m.name == 'gpustack:model_instance_source'
    ).samples
    placements = next(
        m for m in metrics if m.name == 'gpustack:model_instance_placement'
    ).samples
    assert {s.labels['worker_id'] for s in sources} == {'1', '3'}
    assert len(sources) == 2
    expected = {
        (str(worker), str(gpu), str(1 if worker in (1, 2) else 3))
        for worker, gpus in {1: [0, 2, 4, 6], **allocations}.items()
        if cross_worker or worker in (1, 3)
        for gpu in gpus
    }
    assert {
        (
            s.labels['placement_worker_id'],
            s.labels['gpu_index'],
            s.labels['source_worker_id'],
        )
        for s in placements
    } == expected
    assert all(s.labels['source_kind'] == 'vllm_hybrid' for s in placements)
    assert all(
        not ({'endpoint_dp_rank', 'dp_rank', 'engine'} & s.labels.keys())
        for s in placements
    )


@pytest.mark.parametrize(
    'parameters',
    [None, [], ['--data-parallel-hybrid-lb', '--tensor-parallel-size', '99']],
)
def test_hybrid_device_mapping_requires_model_and_valid_topology(parameters):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from gpustack.utils.model_instance_workers import (
        model_instance_metrics_source_inventory,
        model_instance_metrics_placements,
    )
    from tests.worker.test_runtime_metrics import _hybrid_tasks
    from tests.utils.model import make_model

    instance = _runtime_instance(_hybrid_tasks(), gpu_indexes=[0, 1, 2, 3])
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=i, gpu_indexes=[0, 1, 2, 3])
        for i in (2, 3, 4)
    ]
    model = (
        None
        if parameters is None
        else make_model(backend='vLLM', backend_parameters=parameters)
    )
    assert (
        model_instance_metrics_placements(
            instance, model_instance_metrics_source_inventory(instance), model
        )
        == []
    )


@pytest.mark.parametrize("edited", [["--tensor-parallel-size", "4"], []])
def test_hybrid_device_mapping_uses_launch_snapshot_after_role_edit(edited):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker, RoleSpec
    from gpustack.utils.model_instance_workers import (
        model_instance_metrics_source_inventory,
        model_instance_metrics_placements,
    )
    from tests.worker.test_runtime_metrics import _hybrid_tasks
    from tests.utils.model import make_model

    instance = _runtime_instance(
        _hybrid_tasks(), gpu_indexes=[0, 1, 2, 3], role='prefill'
    )
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=i, gpu_indexes=[0, 1, 2, 3])
        for i in (2, 3, 4)
    ]
    model = make_model(
        backend='vLLM', backend_parameters=['--tensor-parallel-size', '99']
    )
    model.roles = [
        RoleSpec(
            name='prefill',
            backend_parameters=[
                '--data-parallel-hybrid-lb',
                '--tensor-parallel-size',
                '8',
                '--data-parallel-size',
                '2',
            ],
        )
    ]
    sources = model_instance_metrics_source_inventory(instance)
    from gpustack.schemas.models import ModelConfigSnapshot, ModelInstanceLaunchIdentity

    instance.pid = 123
    instance.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=list(model.roles[0].backend_parameters),
        launch_identity=ModelInstanceLaunchIdentity.from_instance(instance),
    )
    model.roles[0].backend_parameters = edited
    placements = model_instance_metrics_placements(instance, sources, model)
    assert len(placements) == 16
    assert {(p.worker_id, p.source.worker_id) for p in placements} == {
        (1, 1),
        (2, 1),
        (3, 3),
        (4, 3),
    }


@pytest.mark.parametrize('change', ['missing', 'generation', 'worker', 'pid'])
def test_hybrid_mapping_rejects_unmatched_launch_snapshot(change):
    from gpustack.schemas.models import ModelConfigSnapshot, ModelInstanceLaunchIdentity
    from gpustack.utils.model_instance_workers import (
        model_instance_metrics_source_inventory,
        model_instance_metrics_placements,
    )
    from tests.worker.test_runtime_metrics import _hybrid_tasks

    instance = _runtime_instance(_hybrid_tasks(), pid=123)
    snapshot = ModelConfigSnapshot(
        backend_parameters=['--data-parallel-hybrid-lb'],
        launch_identity=ModelInstanceLaunchIdentity.from_instance(instance),
    )
    instance.model_config_snapshot = None if change == 'missing' else snapshot
    if change == 'generation':
        instance.restart_count += 1
    elif change == 'worker':
        instance.worker_id = 2
    elif change == 'pid':
        instance.pid += 1
    assert (
        model_instance_metrics_placements(
            instance, model_instance_metrics_source_inventory(instance)
        )
        == []
    )


@pytest.mark.asyncio
async def test_exporter_scalar_worker_projection_queries_real_session(monkeypatch):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel.ext.asyncio.session import AsyncSession
    from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
    from gpustack.schemas.workers import Worker, WorkerStatus

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="default",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(
                Worker(
                    id=10,
                    name="worker-10",
                    hostname="worker-10",
                    ip="10.0.0.10",
                    advertise_address="10.0.0.10",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-10",
                    cluster_id=1,
                    state=WorkerStateEnum.READY,
                    labels={"env": "bench"},
                    status=WorkerStatus(),
                )
            )
            await session.commit()

        async with AsyncSession(engine) as session:
            monkeypatch.setattr(
                "gpustack.exporter.exporter.CacheService.all_by_fields",
                AsyncMock(return_value=[]),
            )
            monkeypatch.setattr(
                "gpustack.exporter.exporter.Cluster.all",
                AsyncMock(
                    return_value=[
                        SimpleNamespace(
                            id=1,
                            name="default",
                            provider=ClusterProvider.Docker,
                            state=ClusterStateEnum.READY,
                            cluster_models=[],
                        )
                    ]
                ),
            )
            exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
            metrics = await exporter._collect_metrics(session)
            assert _sample_labels(metrics, "gpustack:worker_status") == {
                "cluster_id": "1",
                "cluster_name": "default",
                "worker_id": "10",
                "worker_name": "worker-10",
                "state": WorkerStateEnum.READY,
            }
            targets = await _metrics_targets(session, is_proxy=False)
            assert targets == [
                {
                    "labels": {"cluster_id": "1", "cluster_name": "default"},
                    "targets": ["10.0.0.10:10151"],
                }
            ]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_metrics_targets_skips_disallowed_worker_addresses(monkeypatch):
    bad_workers = [
        _worker(id=1, name="loopback", advertise_address="127.0.0.1"),
        _worker(
            id=2, name="injected", advertise_address="127.0.0.1:15000/config_dump#"
        ),
        _worker(id=3, name="metadata", advertise_address="169.254.169.254"),
        _worker(
            id=4, name="bad-port", advertise_address="10.0.0.8", metrics_port=70000
        ),
        _worker(id=5, name="valid", advertise_address="10.0.0.9", metrics_port=10151),
    ]
    _patch_target_sources(monkeypatch, bad_workers, services=[])

    targets = await _metrics_targets(SimpleNamespace(), is_proxy=False)

    assert targets == [
        {
            "labels": {"cluster_id": "1", "cluster_name": "default"},
            "targets": ["10.0.0.9:10151"],
        }
    ]


@pytest.mark.asyncio
async def test_worker_metrics_cache_reuses_and_invalidates_on_relevant_changes(
    monkeypatch,
):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel.ext.asyncio.session import AsyncSession
    from gpustack.exporter import exporter as exporter_mod
    from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
    from gpustack.schemas.workers import Worker, WorkerStatus
    from gpustack.server.bus import Event, EventType

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="default",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(
                Worker(
                    id=10,
                    name="worker-10",
                    hostname="worker-10",
                    ip="10.0.0.10",
                    advertise_address="10.0.0.10",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-10",
                    cluster_id=1,
                    state=WorkerStateEnum.READY,
                    labels={"env": "bench"},
                    status=WorkerStatus(),
                )
            )
            await session.commit()

        cluster_name = "default"
        now_box = [100.0]
        monkeypatch.setattr(exporter_mod, "monotonic", lambda: now_box[0])
        monkeypatch.setattr(
            "gpustack.exporter.exporter.CacheService.all_by_fields",
            AsyncMock(return_value=[]),
        )
        monkeypatch.setattr(
            "gpustack.exporter.exporter.Cluster.all",
            AsyncMock(
                side_effect=lambda *_a, **_kw: [
                    SimpleNamespace(
                        id=1,
                        name=cluster_name,
                        provider=ClusterProvider.Docker,
                        state=ClusterStateEnum.READY,
                        cluster_models=[],
                    )
                ]
            ),
        )

        exporter = MetricExporter(SimpleNamespace(metrics_port=10161))

        async with AsyncSession(engine) as session:
            exec_calls = 0
            orig_exec = session.exec

            async def _counting_exec(*args, **kwargs):
                nonlocal exec_calls
                exec_calls += 1
                return await orig_exec(*args, **kwargs)

            monkeypatch.setattr(session, "exec", _counting_exec)

            # First collect populates the worker metrics cache.
            m1 = await exporter._collect_metrics(session)
            assert exec_calls == 1
            assert _sample_labels(m1, "gpustack:worker_status")["state"] == (
                WorkerStateEnum.READY
            )

            # Second collect reuses cached worker metrics without re-querying DB.
            now_box[0] = 105.0
            m2 = await exporter._collect_metrics(session)
            assert exec_calls == 1
            assert m2[2] is m1[2]
            assert m2[3] is m1[3]

            # Status-only worker update events do not invalidate the worker cache.
            exporter_mod._bump_worker_metrics_version(
                Event(
                    type=EventType.UPDATED,
                    id=10,
                    data=None,
                    changed_fields={"status": (None, {}), "heartbeat_time": (1, 2)},
                )
            )
            now_box[0] = 110.0
            m3 = await exporter._collect_metrics(session)
            assert exec_calls == 1
            assert m3[2] is m1[2]

            # State change event (e.g. HA remote or post-commit) invalidates cache.
            exporter_mod._bump_worker_metrics_version(
                Event(
                    type=EventType.UPDATED,
                    id=10,
                    data=None,
                    changed_fields={"state": (["ready"], ["not_ready"])},
                )
            )
            now_box[0] = 115.0
            m4 = await exporter._collect_metrics(session)
            assert exec_calls == 2
            assert m4[2] is not m1[2]

            # Cluster rename invalidates cache via cluster_sig mismatch.
            cluster_name = "renamed"
            now_box[0] = 120.0
            m5 = await exporter._collect_metrics(session)
            assert exec_calls == 3
            assert _sample_labels(m5, "gpustack:worker_status")["cluster_name"] == (
                "renamed"
            )

            # Safety TTL expiry invalidates cache even without events.
            now_box[0] = 120.0 + exporter_mod._WORKER_METRICS_SAFETY_TTL_SECONDS + 1.0
            await exporter._collect_metrics(session)
            assert exec_calls == 4
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_worker_metrics_cache_does_not_mask_mid_query_commit(monkeypatch):
    from gpustack.exporter import exporter as exporter_mod
    from gpustack.schemas.clusters import ClusterProvider, ClusterStateEnum
    from gpustack.server.bus import Event, EventType

    monkeypatch.setattr(
        "gpustack.exporter.exporter.CacheService.all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "gpustack.exporter.exporter.Cluster.all",
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    id=1,
                    name="default",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    cluster_models=[],
                )
            ]
        ),
    )

    state_by_call = [WorkerStateEnum.READY, WorkerStateEnum.NOT_READY]
    call_idx = 0

    class _Session:
        async def exec(self, *_args, **_kwargs):
            nonlocal call_idx
            idx = call_idx
            call_idx += 1
            if idx == 0:
                # Simulate a worker state change committing while the first
                # query is in flight.
                exporter_mod._bump_worker_metrics_version(
                    Event(
                        type=EventType.UPDATED,
                        id=10,
                        data=None,
                        changed_fields={"state": (["ready"], ["not_ready"])},
                    )
                )
            return SimpleNamespace(
                all=lambda: [(10, 1, "worker-10", state_by_call[idx], {})]
            )

    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    session = _Session()

    m1 = await exporter._collect_metrics(session)
    assert _sample_labels(m1, "gpustack:worker_status")["state"] == (
        WorkerStateEnum.READY
    )
    # Next collect must see the version mismatch and refresh to NOT_READY.
    m2 = await exporter._collect_metrics(session)
    assert call_idx == 2
    assert _sample_labels(m2, "gpustack:worker_status")["state"] == (
        WorkerStateEnum.NOT_READY
    )


def test_render_http_metrics_matches_registry_and_respects_runtime_ttl(monkeypatch):
    from prometheus_client import CollectorRegistry, generate_latest
    from prometheus_client.core import GaugeMetricFamily, InfoMetricFamily
    from gpustack.exporter import exporter as exporter_mod

    now_box = [100.0]
    monkeypatch.setattr(exporter_mod, "monotonic", lambda: now_box[0])

    class _OtherCollector:
        def collect(self):
            g = GaugeMetricFamily("custom_other_gauge", "Other collector metric")
            g.add_metric([], 42.0)
            yield g

    registry = CollectorRegistry()
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    registry.register(_OtherCollector())
    registry.register(exporter)

    worker_info = InfoMetricFamily("gpustack:worker", "Worker info")
    worker_info.add_metric(["worker_id"], {"worker_id": "1"})
    worker_status = GaugeMetricFamily(
        "gpustack:worker_status", "Worker status", labels=["worker_id"]
    )
    worker_status.add_metric(["1"], 1)
    model_info = InfoMetricFamily("gpustack:model", "Model info")
    model_info.add_metric(["model_id"], {"model_id": "2"})
    source_info = InfoMetricFamily("gpustack:model_instance_source", "Runtime source")
    source_info.add_metric(["model_instance_id"], {"model_instance_id": "3"})

    metrics = [worker_info, worker_status, model_info, source_info]
    worker_bytes = generate_latest(
        exporter_mod._StaticMetricsCollector((worker_info, worker_status))
    )
    exporter._worker_metrics_cache = exporter_mod._WorkerMetricsCache(
        cached_at=now_box[0],
        version=1,
        cluster_sig=((1, "default"),),
        worker_info=worker_info,
        worker_status=worker_status,
        worker_names_by_cluster={1: {1: "w1"}},
        worker_count=1,
        worker_bytes=worker_bytes,
    )
    exporter._cache_metrics = (metrics, now_box[0])

    before_expiry = exporter.render_http_metrics(registry).decode()
    assert "custom_other_gauge 42.0" in before_expiry
    assert 'gpustack:worker_info{worker_id="1"} 1.0' in before_expiry
    assert 'gpustack:worker_status{worker_id="1"} 1.0' in before_expiry
    assert 'gpustack:model_info{model_id="2"} 1.0' in before_expiry
    assert 'gpustack:model_instance_source_info{model_instance_id="3"} 1.0' in (
        before_expiry
    )

    now_box[0] = 100.0 + exporter_mod._RUNTIME_INFO_TTL_SECONDS + 1.0
    after_expiry = exporter.render_http_metrics(registry).decode()
    assert "custom_other_gauge 42.0" in after_expiry
    assert 'gpustack:worker_status{worker_id="1"} 1.0' in after_expiry
    assert "gpustack:model_instance_source_info" not in after_expiry


@pytest.mark.asyncio
async def test_metrics_targets_excludes_soft_deleted_workers_in_sql(monkeypatch):
    from datetime import datetime, timezone
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel.ext.asyncio.session import AsyncSession
    from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
    from gpustack.schemas.workers import Worker, WorkerStatus

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="default",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(
                Worker(
                    id=10,
                    name="active-worker",
                    hostname="active-worker",
                    ip="10.0.0.10",
                    advertise_address="10.0.0.10",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-10",
                    cluster_id=1,
                    state=WorkerStateEnum.READY,
                    status=WorkerStatus(),
                )
            )
            session.add(
                Worker(
                    id=11,
                    name="deleted-worker",
                    hostname="deleted-worker",
                    ip="10.0.0.11",
                    advertise_address="10.0.0.11",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="uuid-11",
                    cluster_id=1,
                    state=WorkerStateEnum.READY,
                    deleted_at=datetime.now(timezone.utc),
                    status=WorkerStatus(),
                )
            )
            await session.commit()

        async with AsyncSession(engine) as session:
            monkeypatch.setattr(
                "gpustack.exporter.exporter.CacheService.all_by_fields",
                AsyncMock(return_value=[]),
            )
            targets = await _metrics_targets(session, is_proxy=False)
            assert targets == [
                {
                    "labels": {"cluster_id": "1", "cluster_name": "default"},
                    "targets": ["10.0.0.10:10151"],
                }
            ]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_worker_metrics_cache_does_not_mask_commit_between_cluster_and_worker_queries(
    monkeypatch,
):
    from gpustack.exporter import exporter as exporter_mod
    from gpustack.schemas.clusters import ClusterProvider, ClusterStateEnum
    from gpustack.server.bus import Event, EventType

    cluster_call = 0

    async def _cluster_all(*_args, **_kwargs):
        nonlocal cluster_call
        cluster_call += 1
        if cluster_call == 1:
            # Simulate a worker state change committing after the first session
            # query has already established a REPEATABLE READ snapshot, before
            # the workers query executes.
            exporter_mod._bump_worker_metrics_version(
                Event(
                    type=EventType.UPDATED,
                    id=10,
                    data=None,
                    changed_fields={"state": (["ready"], ["not_ready"])},
                )
            )
        return [
            SimpleNamespace(
                id=1,
                name="default",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                cluster_models=[],
            )
        ]

    monkeypatch.setattr(
        "gpustack.exporter.exporter.CacheService.all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr("gpustack.exporter.exporter.Cluster.all", _cluster_all)

    state_by_call = [WorkerStateEnum.READY, WorkerStateEnum.NOT_READY]
    exec_idx = 0

    class _Session:
        async def exec(self, *_args, **_kwargs):
            nonlocal exec_idx
            idx = exec_idx
            exec_idx += 1
            return SimpleNamespace(
                all=lambda: [(10, 1, "worker-10", state_by_call[idx], {})]
            )

    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    session = _Session()

    m1 = await exporter._collect_metrics(session)
    assert _sample_labels(m1, "gpustack:worker_status")["state"] == (
        WorkerStateEnum.READY
    )
    # Next collect must see the version mismatch and refresh to NOT_READY.
    m2 = await exporter._collect_metrics(session)
    assert exec_idx == 2
    assert _sample_labels(m2, "gpustack:worker_status")["state"] == (
        WorkerStateEnum.NOT_READY
    )


def test_render_http_metrics_lazily_formats_once_per_refresh_with_cached_worker_bytes(
    monkeypatch,
):
    from prometheus_client import CollectorRegistry, generate_latest
    from prometheus_client.core import GaugeMetricFamily, InfoMetricFamily
    from gpustack.exporter import exporter as exporter_mod

    registry = CollectorRegistry()
    exporter = MetricExporter(SimpleNamespace(metrics_port=10161))
    registry.register(exporter)

    worker_info = InfoMetricFamily("gpustack:worker", "Worker info")
    worker_info.add_metric(["worker_id"], {"worker_id": "1"})
    worker_status = GaugeMetricFamily(
        "gpustack:worker_status", "Worker status", labels=["worker_id"]
    )
    worker_status.add_metric(["1"], 1)
    worker_bytes = generate_latest(
        exporter_mod._StaticMetricsCollector((worker_info, worker_status))
    )
    exporter._worker_metrics_cache = exporter_mod._WorkerMetricsCache(
        cached_at=0.0,
        version=1,
        cluster_sig=((1, "default"),),
        worker_info=worker_info,
        worker_status=worker_status,
        worker_names_by_cluster={1: {1: "w1"}},
        worker_count=1,
        worker_bytes=worker_bytes,
    )

    instance_status_v1 = GaugeMetricFamily(
        "gpustack:model_instance_status",
        "Instance status",
        labels=["model_instance_id"],
    )
    instance_status_v1.add_metric(["1"], 1)

    render_calls = []
    orig_render = exporter_mod._render_exporter_exposition

    def _recording_render(metrics, *, worker_bytes=None):
        render_calls.append(worker_bytes)
        return orig_render(metrics, worker_bytes=worker_bytes)

    monkeypatch.setattr(exporter_mod, "_render_exporter_exposition", _recording_render)

    # Updating _cache_metrics does no dynamic formatting until scraped.
    exporter._cache_metrics = ([worker_info, worker_status, instance_status_v1], 100.0)
    assert render_calls == []

    # First scrape formats dynamic metrics once, splicing pre-rendered worker_bytes.
    first = exporter.render_http_metrics(registry)
    assert len(render_calls) == 1
    assert render_calls[0] == worker_bytes
    assert b'gpustack:worker_status{worker_id="1"} 1.0' in first
    assert b'gpustack:model_instance_status{model_instance_id="1"} 1.0' in first

    # Subsequent scrapes within the same refresh reuse cached bytes.
    second = exporter.render_http_metrics(registry)
    assert second == first
    assert len(render_calls) == 1

    # A new refresh invalidates the lazy exposition cache on the next scrape.
    instance_status_v2 = GaugeMetricFamily(
        "gpustack:model_instance_status",
        "Instance status",
        labels=["model_instance_id"],
    )
    instance_status_v2.add_metric(["2"], 1)
    exporter._cache_metrics = ([worker_info, worker_status, instance_status_v2], 103.0)
    assert len(render_calls) == 1

    third = exporter.render_http_metrics(registry)
    assert len(render_calls) == 2
    assert b'gpustack:model_instance_status{model_instance_id="2"} 1.0' in third
