"""Regression tests verifying workers fetch assigned models on demand with
bounded caching/throttling instead of opening cluster-wide Model watch streams."""

from types import SimpleNamespace
from unittest.mock import Mock

from gpustack.schemas.models import BackendEnum, Model, ModelInstance
from gpustack.worker import serve_manager as serve_manager_mod
from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
from gpustack.worker.serve_manager import ServeManager


def _make_aggregator(instances, *, model_by_id=None, watch_started=False):
    worker = SimpleNamespace(
        id=7,
        name="worker-7",
        ip="10.0.0.7",
        cluster_id=1,
        me=True,
    )
    model_map = model_by_id or {}

    def _get_model(id, use_cache=True):
        return model_map[id]

    models_client = SimpleNamespace(
        _watch_started=watch_started,
        get=Mock(side_effect=_get_model),
        list=Mock(return_value=SimpleNamespace(items=list(model_map.values()))),
    )
    client = SimpleNamespace(
        workers=SimpleNamespace(get=Mock(return_value=worker)),
        model_instances=SimpleNamespace(
            list=Mock(return_value=SimpleNamespace(items=instances))
        ),
        models=models_client,
    )
    agg = RuntimeMetricsAggregator(
        cache={}, worker_id_getter=lambda: 7, clientset=client
    )
    return agg, client


def test_serve_manager_has_no_cluster_wide_watch_models_loop():
    assert not hasattr(ServeManager, "watch_models")


def test_serve_manager_refresh_model_throttles_empty_backend_version_polling(
    monkeypatch,
):
    """Repeated sync passes for an instance whose model has no backend_version
    must not poll GET /v2/models/{id} on every 3s tick."""
    now = [1000.0]
    monkeypatch.setattr(serve_manager_mod.time, "monotonic", lambda: now[0])

    model = Model(
        id=11,
        name="custom-img-model",
        cluster_id=1,
        source="huggingface",
        huggingface_repo_id="org/repo",
        backend=BackendEnum.VLLM,
        image_name="vllm/vllm-openai:custom",
        backend_version=None,
    )
    mi = ModelInstance(
        id=101,
        name="custom-img-model-1",
        model_id=11,
        model_name="custom-img-model",
        cluster_id=1,
        source="huggingface",
    )

    clientset = SimpleNamespace(
        models=SimpleNamespace(get=Mock(return_value=model)),
    )
    manager = ServeManager.__new__(ServeManager)
    manager._clientset_getter = lambda: clientset
    manager._model_cache_by_instance = {}
    manager._model_refresh_at_by_instance = {}

    # Simulate 20 consecutive 3s sync ticks (0s..57s): only the initial read hits HTTP.
    for tick in range(20):
        now[0] = 1000.0 + tick * 3.0
        cached = manager._get_model(mi)
        if not cached.backend_version:
            cached = manager._refresh_model(mi)
        assert cached.id == 11
    assert clientset.models.get.call_count == 1

    # Once the cooldown window elapses, a single refresh hits HTTP again.
    now[0] = 1000.0 + manager._MODEL_REFRESH_MIN_INTERVAL_SECONDS + 1.0
    manager._refresh_model(mi)
    assert clientset.models.get.call_count == 2


def test_idle_worker_makes_zero_model_requests_in_runtime_metrics():
    agg, client = _make_aggregator([])
    instances, models = agg._list_worker_models(7)
    assert instances.items == []
    assert models.items == []
    client.models.list.assert_not_called()
    client.models.get.assert_not_called()


def test_active_worker_fetches_only_assigned_models_and_caches_locally():
    m10 = SimpleNamespace(id=10, name="model-10")
    m20 = SimpleNamespace(id=20, name="model-20")
    mi1 = SimpleNamespace(id=1, model_id=10)
    mi2 = SimpleNamespace(id=2, model_id=10)
    mi3 = SimpleNamespace(id=3, model_id=20)
    agg, client = _make_aggregator(
        [mi1, mi2, mi3], model_by_id={10: m10, 20: m20}, watch_started=False
    )

    _, models1 = agg._list_worker_models(7)
    assert [m.id for m in models1.items] == [10, 20]
    assert client.models.get.call_count == 2
    client.models.list.assert_not_called()

    # Second pass reuses the per-worker assigned-model TTL cache with 0 API calls.
    _, models2 = agg._list_worker_models(7)
    assert [m.id for m in models2.items] == [10, 20]
    assert client.models.get.call_count == 2

    # When instance on model 20 leaves, model 20 is pruned from the local cache.
    client.model_instances.list.return_value = SimpleNamespace(items=[mi1])
    _, models3 = agg._list_worker_models(7)
    assert [m.id for m in models3.items] == [10]
    assert 20 not in agg._assigned_model_cache
